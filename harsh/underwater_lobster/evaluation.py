"""One evaluator for every lobster-detection experiment (raw, enhanced, augmented).

Every arm is scored here, on the canonical split, from a predictions file, so
numbers are comparable regardless of which notebook trained the model.

Predictions file (JSONL, one line per image, pixel coordinates of the ORIGINAL frame):
    {"id": "<image stem>", "boxes": [[x1, y1, x2, y2, score], ...]}
Images missing from the file count as "no detections". Produce it with
`predict` below (which applies the arm's preprocessing to raw images) or any
other tool that writes this format.

Metrics (single class, IoU-based, COCO-style greedy matching by score):
* AP50, AP75, AP50-95 - 101-point interpolated AP, max 100 detections per image.
  Cross-checked against pycocotools in tests. Close to, but not identical to,
  Ultralytics' own val numbers; compare arms only with this evaluator.
* recall@FPPI - recall (IoU 0.5) at the most permissive score threshold that keeps
  false positives per image <= the target (default 0.1 and 0.5). Threshold-free.
* operating point - at one confidence threshold (chosen on validation, never on
  test): precision, recall, F1, FP/image, FP per negative image, fraction of
  negative images with any FP.
* slices - the same metrics on condition subsets (dark, low_contrast, red_lit,
  border_heavy, crowded) and recall by box size (small/medium/large).
* per-group metrics and group-bootstrap 95% intervals (deployments resampled with
  replacement, because frames within a deployment are not independent).
* paired comparison of two arms across seeds and folds: the same bootstrap
  resamples are applied to both arms; reports the difference and its interval.

    python -m underwater_lobster.evaluation report  --pred P.jsonl --fold holdout --split val
    python -m underwater_lobster.evaluation compare --a holdout:A1.jsonl --a holdout:A2.jsonl \
                                                    --b holdout:B1.jsonl --b holdout:B2.jsonl
    python -m underwater_lobster.evaluation predict --weights best.pt --images DIR \
                                                    --fold holdout --split val --out P.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

from .canonical import OUT, load, partition

IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
REC_POINTS = np.linspace(0.0, 1.0, 101)
SIZE_NAMES = ("small", "medium", "large")
TAGS = ("dark", "low_contrast", "red_lit", "border_heavy", "crowded")
FPPI_TARGETS = (0.1, 0.5)
MAX_DET = 100


# ---------------------------------------------------------------- inputs
def load_predictions(path) -> dict[str, np.ndarray]:
    preds = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in preds:
                raise ValueError(f"{path}:{n}: duplicate id {row['id']}")
            b = np.asarray(row["boxes"], dtype=np.float64).reshape(-1, 5)
            if not np.isfinite(b).all() or (b[:, 2] < b[:, 0]).any() or (b[:, 3] < b[:, 1]).any():
                raise ValueError(f"{path}:{n}: invalid box")
            preds[row["id"]] = b
    return preds


def gt_xyxy(record) -> np.ndarray:
    W, H = record["width"], record["height"]
    b = np.asarray(record["boxes"], dtype=np.float64).reshape(-1, 4)
    return np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def greedy_match(ious: np.ndarray, thr: float) -> np.ndarray:
    """COCO matching: detections in score order take the best unmatched GT with IoU >= thr.
    Returns matched GT index per detection (-1 = false positive)."""
    out = np.full(ious.shape[0], -1)
    taken = np.zeros(ious.shape[1], dtype=bool)
    for d in range(ious.shape[0]):
        best, best_iou = -1, min(thr, 1 - 1e-10)
        for g in range(ious.shape[1]):
            if not taken[g] and ious[d, g] >= best_iou:
                best, best_iou = g, ious[d, g]
        if best >= 0:
            taken[best] = True
            out[d] = best
    return out


# ---------------------------------------------------------------- core
class Evaluation:
    """Matched detections for one prediction set on one image subset.

    All metrics accept per-image weights so group bootstraps need no re-matching.
    """

    def __init__(self, records, preds: dict, conditions: dict | None = None, max_det: int = MAX_DET):
        self.records = list(records)
        self.ids = [r["id"] for r in self.records]
        self.groups = sorted({r["group"] for r in self.records})
        gidx = {g: i for i, g in enumerate(self.groups)}
        self.image_group = np.array([gidx[r["group"]] for r in self.records])
        n = len(self.records)
        self.npos = np.zeros(n)
        self.npos_size = np.zeros((n, 3))
        self.negative = np.zeros(n, dtype=bool)
        self.tags = {t: np.zeros(n, dtype=bool) for t in TAGS}
        self.missing_predictions = 0
        scores, img, tps, sizes = [], [], [], []
        for i, r in enumerate(self.records):
            gt = gt_xyxy(r)
            self.npos[i] = len(gt)
            self.negative[i] = not len(gt)
            cond = (conditions or {}).get(r["id"], {})
            for t in cond.get("tags", []):
                if t in self.tags:
                    self.tags[t][i] = True
            gsize = np.array([SIZE_NAMES.index(s) for s in cond.get("box_sizes", [])] or
                             [_size_index(b, r) for b in r["boxes"]], dtype=int)
            for s in gsize:
                self.npos_size[i, s] += 1
            if r["id"] not in preds:
                self.missing_predictions += 1
                continue
            d = preds[r["id"]]
            d = d[np.argsort(-d[:, 4], kind="mergesort")][:max_det]
            ious = iou_matrix(d[:, :4], gt)
            m = np.stack([greedy_match(ious, t) for t in IOU_THRESHOLDS])  # (10, k)
            scores.append(d[:, 4])
            img.append(np.full(len(d), i))
            tps.append(m >= 0)
            m50 = m[0]
            sizes.append(np.where(m50 >= 0, gsize[np.clip(m50, 0, None)] if len(gsize) else -1, -1))
        if scores:
            s = np.concatenate(scores)
            order = np.argsort(-s, kind="mergesort")
            self.score = s[order]
            self.img = np.concatenate(img)[order]
            self.tp = np.concatenate(tps, axis=1)[:, order]
            self.tp_size = np.concatenate(sizes)[order]
        else:
            self.score = np.zeros(0)
            self.img = np.zeros(0, dtype=int)
            self.tp = np.zeros((len(IOU_THRESHOLDS), 0), dtype=bool)
            self.tp_size = np.zeros(0, dtype=int)

    # -- weights helpers
    def _w(self, weights=None, mask=None):
        w = np.ones(len(self.records)) if weights is None else np.asarray(weights, dtype=np.float64)
        return w * mask if mask is not None else w

    def group_weights(self, counts) -> np.ndarray:
        """Per-image weights from per-group multiplicities (bootstrap)."""
        return np.asarray(counts, dtype=np.float64)[self.image_group]

    # -- threshold-free metrics
    def ap(self, weights=None, mask=None) -> dict:
        w = self._w(weights, mask)
        npos = float((w * self.npos).sum())
        if npos <= 0:
            return dict(ap50=None, ap75=None, ap50_95=None)
        wd = w[self.img]
        aps = []
        for t in range(len(IOU_THRESHOLDS)):
            tp = np.cumsum(wd * self.tp[t])
            fp = np.cumsum(wd * ~self.tp[t])
            aps.append(_interp_ap(tp / npos, tp / np.maximum(tp + fp, np.spacing(1))))
        return dict(ap50=aps[0], ap75=aps[5], ap50_95=float(np.mean(aps)))

    def recall_at_fppi(self, target: float, weights=None, mask=None, size: int | None = None):
        w = self._w(weights, mask)
        n_img = float(w.sum())
        npos = float((w * (self.npos if size is None else self.npos_size[:, size])).sum())
        if npos <= 0 or n_img <= 0:
            return None
        wd = w[self.img]
        hit = self.tp[0] if size is None else (self.tp_size == size)
        tp = np.cumsum(wd * hit)
        fp = np.cumsum(wd * ~self.tp[0])
        ok = np.nonzero(fp <= target * n_img + 1e-9)[0]
        return float(tp[ok[-1]] / npos) if len(ok) else 0.0

    # -- operating point
    def at_threshold(self, threshold: float, weights=None, mask=None) -> dict:
        w = self._w(weights, mask)
        keep = self.score >= threshold
        wd = w[self.img]
        tp = float((wd * (keep & self.tp[0])).sum())
        fp_img = np.bincount(self.img[keep & ~self.tp[0]], minlength=len(self.records)).astype(float)
        fp = float((w * fp_img).sum())
        npos = float((w * self.npos).sum())
        neg_w = w * self.negative
        n_img, n_neg = float(w.sum()), float(neg_w.sum())
        by_size = {}
        for k, name in enumerate(SIZE_NAMES):
            tot = float((w * self.npos_size[:, k]).sum())
            hit = float((wd * (keep & (self.tp_size == k))).sum())
            by_size[name] = None if tot <= 0 else hit / tot
        prec = tp / (tp + fp) if tp + fp > 0 else None
        rec = tp / npos if npos > 0 else None
        return dict(threshold=threshold, tp=tp, fp=fp, fn=npos - tp, precision=prec, recall=rec,
                    f1=(2 * prec * rec / (prec + rec)) if prec and rec else 0.0,
                    fp_per_image=fp / n_img if n_img else None,
                    fp_per_negative_image=float((neg_w * fp_img).sum() / n_neg) if n_neg else None,
                    negative_images_with_fp=float((neg_w * (fp_img > 0)).sum() / n_neg) if n_neg else None,
                    recall_by_size=by_size)

    def choose_threshold(self, rule: str = "f1") -> float:
        """Pick a confidence threshold on THIS (validation) set. rule: 'f1' or 'fppi=<x>'."""
        cands = np.unique(np.round(self.score, 4))
        cands = cands[cands >= 0.01] if (cands >= 0.01).any() else cands
        if not len(cands):
            return 0.5
        tp_cum = np.cumsum(self.tp[0])
        fp_cum = np.cumsum(~self.tp[0])
        k = np.searchsorted(-self.score, -cands, side="right")  # detections with score >= t
        tp = np.where(k > 0, tp_cum[np.clip(k - 1, 0, None)], 0)
        fp = np.where(k > 0, fp_cum[np.clip(k - 1, 0, None)], 0)
        npos = self.npos.sum()
        if rule == "f1":
            f1 = 2 * tp / np.maximum(2 * tp + fp + (npos - tp), 1e-12)
            best = np.flatnonzero(f1 >= f1.max() - 1e-12)
            return float(cands[best].max())  # ties -> stricter threshold
        if rule.startswith("fppi="):
            target = float(rule.split("=")[1])
            ok = cands[fp / len(self.records) <= target + 1e-12]
            return float(ok.min()) if len(ok) else float(cands.max())
        raise ValueError(rule)

    # -- full report
    def summary(self, threshold: float | None = None, weights=None, mask=None) -> dict:
        out = dict(images=int(self._w(weights, mask).astype(bool).sum()),
                   gt_boxes=int((self._w(weights, mask) * self.npos).sum()),
                   **self.ap(weights, mask))
        for f in FPPI_TARGETS:
            out[f"recall@{f}fppi"] = self.recall_at_fppi(f, weights, mask)
        for k, name in enumerate(SIZE_NAMES):
            out[f"recall@0.5fppi_{name}"] = self.recall_at_fppi(0.5, weights, mask, size=k)
        if threshold is not None:
            out["operating_point"] = self.at_threshold(threshold, weights, mask)
        return out

    def report(self, threshold: float | None = None, bootstrap: int = 1000, seed: int = 0) -> dict:
        rep = dict(overall=self.summary(threshold), missing_predictions=self.missing_predictions)
        rep["slices"] = {t: self.summary(threshold, mask=self.tags[t]) for t in TAGS if self.tags[t].any()}
        rep["slices"]["negatives_only"] = dict(
            images=int(self.negative.sum()),
            **({"operating_point": self.at_threshold(threshold, mask=self.negative)} if threshold is not None else {}))
        rep["per_group"] = {g: self.summary(threshold, mask=(self.image_group == i))
                            for i, g in enumerate(self.groups)}
        if bootstrap:
            rep["bootstrap_95ci"] = group_bootstrap_ci({"_": [self]}, n=bootstrap, seed=seed)
        return rep


def _interp_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    if not len(recall):
        return 0.0
    env = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, REC_POINTS, side="left")
    q = np.where(idx < len(env), env[np.clip(idx, 0, len(env) - 1)], 0.0)
    return float(q.mean())


def _size_index(box, record) -> int:
    s = (box[2] * record["width"] * box[3] * record["height"]) ** 0.5
    return 0 if s < 100 else 1 if s < 200 else 2


# ---------------------------------------------------------------- bootstrap / comparison
METRICS = {
    "ap50_95": lambda e, w: e.ap(w)["ap50_95"],
    "ap50": lambda e, w: e.ap(w)["ap50"],
    "recall@0.5fppi": lambda e, w: e.recall_at_fppi(0.5, w),
    "recall@0.1fppi": lambda e, w: e.recall_at_fppi(0.1, w),
}


def _arm_value(arm: dict, metric: str, counts: dict | None):
    """Mean over folds of (mean over seeds) for one arm; counts = per-fold group multiplicities."""
    vals = []
    for fold, evals in arm.items():
        w = None if counts is None else evals[0].group_weights(counts[fold])
        seed_vals = [METRICS[metric](e, w) for e in evals]
        if any(v is None for v in seed_vals):
            return None
        vals.append(np.mean(seed_vals))
    return float(np.mean(vals))


def _check_arm(arm: dict):
    for fold, evals in arm.items():
        ref = evals[0]
        for e in evals[1:]:
            if e.ids != ref.ids:
                raise ValueError(f"fold {fold}: seeds were evaluated on different images")


def group_bootstrap_ci(arm: dict, n: int = 1000, seed: int = 0, metrics=METRICS) -> dict:
    _check_arm(arm)
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in metrics}
    for _ in range(n):
        counts = {f: _resample(len(ev[0].groups), rng) for f, ev in arm.items()}
        for m in metrics:
            v = _arm_value(arm, m, counts)
            if v is not None:
                draws[m].append(v)
    return {m: dict(point=_arm_value(arm, m, None),
                    low=float(np.percentile(d, 2.5)) if d else None,
                    high=float(np.percentile(d, 97.5)) if d else None) for m, d in draws.items()}


def _resample(k: int, rng) -> np.ndarray:
    return np.bincount(rng.integers(0, k, k), minlength=k)


def compare(arm_a: dict, arm_b: dict, n: int = 2000, seed: int = 0, metrics=METRICS) -> dict:
    """Paired group-bootstrap of (B - A). Arms map fold -> list of Evaluations (one per seed).
    Both arms must cover the same folds and the same images in each fold."""
    _check_arm(arm_a)
    _check_arm(arm_b)
    if set(arm_a) != set(arm_b):
        raise ValueError("Arms cover different folds")
    for f in arm_a:
        if arm_a[f][0].ids != arm_b[f][0].ids:
            raise ValueError(f"Fold {f}: arms evaluated on different images")
    rng = np.random.default_rng(seed)
    out = {}
    samples = [{f: _resample(len(arm_a[f][0].groups), rng) for f in arm_a} for _ in range(n)]
    for m in metrics:
        a0, b0 = _arm_value(arm_a, m, None), _arm_value(arm_b, m, None)
        diffs = []
        for c in samples:
            a, b = _arm_value(arm_a, m, c), _arm_value(arm_b, m, c)
            if a is not None and b is not None:
                diffs.append(b - a)
        d = np.array(diffs)
        seed_sd = lambda arm: float(np.mean([np.std([METRICS[m](e, None) for e in ev], ddof=1)
                                             if len(ev) > 1 else np.nan for ev in arm.values()]))
        out[m] = dict(a=a0, b=b0, diff=None if a0 is None or b0 is None else b0 - a0,
                      ci_low=float(np.percentile(d, 2.5)) if len(d) else None,
                      ci_high=float(np.percentile(d, 97.5)) if len(d) else None,
                      prob_b_better=float((d > 0).mean()) if len(d) else None,
                      seed_sd_a=seed_sd(arm_a), seed_sd_b=seed_sd(arm_b))
    # Per-group view on the primary metric (first seed-average per group).
    per_group = {}
    for f in arm_a:
        e = arm_a[f][0]
        for i, g in enumerate(e.groups):
            mask = (e.image_group == i).astype(float)
            va = [x.ap(mask)["ap50_95"] for x in arm_a[f]]
            vb = [x.ap(mask)["ap50_95"] for x in arm_b[f]]
            if None not in va and None not in vb:
                per_group[g] = float(np.mean(vb) - np.mean(va))
    out["per_group_ap50_95_diff"] = per_group
    out["groups_b_better"] = sum(v > 0 for v in per_group.values())
    out["groups_a_better"] = sum(v < 0 for v in per_group.values())
    out["bootstrap"] = dict(resamples=n, seed=seed, unit="deployment group, resampled within each fold")
    return out


# ---------------------------------------------------------------- prediction helper
def predict(weights, records, images_dir, out_path, imgsz=960, conf=0.001, iou=0.7,
            max_det=300, device=None, preprocess: str | None = None, batch: int = 8):
    """Run an Ultralytics model on RAW images and write the predictions JSONL.

    `preprocess` is 'module:function' taking and returning a BGR uint8 image of the
    same size; it must be the exact function used to build that arm's training images.
    """
    import cv2
    from ultralytics import YOLO
    fn = None
    if preprocess:
        mod, name = preprocess.split(":")
        fn = getattr(importlib.import_module(mod), name)
    found = {p.stem: p for p in Path(images_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    model = YOLO(str(weights))
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(out_path)
    with out_path.open("w") as f:
        for start in range(0, len(records), batch):
            chunk = records[start:start + batch]
            ims = []
            for r in chunk:
                im = cv2.imread(str(found[r["id"]]))
                if im is None:
                    raise ValueError(f"Cannot decode {found[r['id']]}")
                if fn is not None:
                    pim = fn(im)
                    if pim.shape != im.shape or pim.dtype != np.uint8:
                        raise ValueError("preprocess must keep shape and uint8 dtype")
                    im = pim
                ims.append(im)
            results = model.predict(ims, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det,
                                    device=device, verbose=False)
            for r, res in zip(chunk, results):
                b = res.boxes
                rows = [] if b is None else np.concatenate(
                    [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1).round(3).tolist()
                f.write(json.dumps({"id": r["id"], "boxes": rows}) + "\n")
    meta = dict(weights=str(weights), weights_sha256=_sha(weights), imgsz=imgsz, conf=conf, iou=iou,
                max_det=max_det, preprocess=preprocess, images=len(records))
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return out_path


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- CLI
def build_eval(pred_path, fold, split, canonical=OUT, allow_test=False):
    if split == "test" and not allow_test:
        raise SystemExit("Test evaluation is locked. Choose the configuration on validation first, "
                         "then pass --allow-test once for the final, pre-registered model.")
    records = partition(load(canonical), fold)[split]
    cond_path = Path(canonical) / "conditions.json"
    conditions = json.loads(cond_path.read_text())["images"] if cond_path.exists() else None
    preds = load_predictions(pred_path)
    extra = set(preds) - {r["id"] for r in records}
    ev = Evaluation(records, preds, conditions)
    ev.extra_predictions = len(extra)
    return ev


def _parse_arm(specs, split, canonical, allow_test):
    arm = {}
    for s in specs:
        fold, path = s.split(":", 1)
        arm.setdefault(fold, []).append(build_eval(path, fold, split, canonical, allow_test))
    return arm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--pred", required=True)
    r.add_argument("--fold", default="holdout")
    r.add_argument("--split", default="val", choices=["val", "test"])
    r.add_argument("--threshold", type=float, help="fixed operating threshold (e.g. chosen on val)")
    r.add_argument("--choose-threshold", default=None, help="'f1' or 'fppi=0.1' (validation only)")
    r.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument("--allow-test", action="store_true")
    r.add_argument("--canonical", type=Path, default=OUT)
    r.add_argument("--out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("--a", action="append", required=True, help="fold:predictions.jsonl (repeat per seed/fold)")
    c.add_argument("--b", action="append", required=True)
    c.add_argument("--split", default="val", choices=["val", "test"])
    c.add_argument("--bootstrap", type=int, default=2000)
    c.add_argument("--allow-test", action="store_true")
    c.add_argument("--canonical", type=Path, default=OUT)
    c.add_argument("--out", type=Path)
    q = sub.add_parser("predict")
    q.add_argument("--weights", required=True)
    q.add_argument("--images", required=True, type=Path, help="folder searched recursively for RAW images")
    q.add_argument("--fold", default="holdout")
    q.add_argument("--split", default="val", choices=["train", "val", "test"])
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--imgsz", type=int, default=960)
    q.add_argument("--preprocess", help="module:function applied to each raw BGR image")
    q.add_argument("--device")
    q.add_argument("--canonical", type=Path, default=OUT)
    a = p.parse_args()

    if a.cmd == "predict":
        recs = partition(load(a.canonical), a.fold)[a.split]
        print(predict(a.weights, recs, a.images, a.out, imgsz=a.imgsz, device=a.device, preprocess=a.preprocess))
        return
    canon = json.loads((a.canonical / "summary.json").read_text())
    if a.cmd == "report":
        if a.choose_threshold and a.split == "test":
            raise SystemExit("Never choose a threshold on test; pass --threshold from validation.")
        ev = build_eval(a.pred, a.fold, a.split, a.canonical, a.allow_test)
        thr = a.threshold if a.threshold is not None else (
            ev.choose_threshold(a.choose_threshold) if a.choose_threshold else None)
        res = dict(canonical=canon["version"], canonical_fingerprint=canon["content_fingerprint"],
                   predictions=str(a.pred), predictions_sha256=_sha(a.pred), fold=a.fold, split=a.split,
                   threshold_source=("given" if a.threshold is not None else
                                     f"chosen on this {a.split} set by {a.choose_threshold}" if a.choose_threshold else None),
                   extra_predictions_ignored=ev.extra_predictions, **ev.report(thr, a.bootstrap))
    else:
        A = _parse_arm(a.a, a.split, a.canonical, a.allow_test)
        B = _parse_arm(a.b, a.split, a.canonical, a.allow_test)
        res = dict(canonical=canon["version"], canonical_fingerprint=canon["content_fingerprint"],
                   split=a.split, arm_a=a.a, arm_b=a.b, **compare(A, B, n=a.bootstrap))
    text = json.dumps(res, indent=2)
    if a.out:
        if a.out.exists():
            raise FileExistsError(a.out)
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
