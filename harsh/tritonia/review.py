"""Human review of the labels: confirm missed slugs on val/test and clean the pseudo-labels.

    # 1. build the review pages (CPU is enough; reads frames from the videos)
    python tritonia/review.py build --work D:/review --data D:/raw --gt-from D:/work_v2_selftrain \
        --tracks teacher=D:/work_v2/tracks/val_distance student=D:/work_v2_selftrain/tracks/val_distance
    # 2. open review/review_<page>.html in a browser, press Y / N / U per item, "Download decisions"
    # 3. apply the decisions and rescore every track folder on the corrected labels
    python tritonia/review.py apply --work D:/review --decisions review_decisions_val.json review_decisions_test.json

Why: every visible slug was meant to be clicked, but the 12 Nov audit found clearly visible slugs that were not.
They are scored as false alarms on val/test and taught as background in training. Two kinds of review item:

  false_alarm  a predicted track on a val/test video whose detections, on frames the annotator labelled, are far
               from every labelled slug (>= REVIEW_MIN_FP of them). Tracks from several models that cover the same
               object are merged into one item, so the added labels are the same for every model (fair rescoring).
               "slug" -> its detections become extra ground truth in gt/<video>_added.csv.
  pseudo       one pseudo-label track on a training video (gt/<video>_pseudo.csv, made by pseudolabel.py).
               Only "slug" tracks stay in the pseudo-labels when the decisions are applied.

Added points go only on frames that were already labelled, so the set of scored frames does not change;
evaluate(..., added_labels=True) then reads them as normal ground truth (never as clicks).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import crop_cam, find_days, get_profile, load_json, safe, save_json, split_of, Stack
from evaluate import evaluate, load_gt
from review_page import write_page

REVIEW_MIN_FP = 12       # unmatched detections on labelled frames (12 x 5 s = 1 min) before a track is worth a look
MERGE_COVER = 0.5        # a track joins an item when this share of its unmatched detections overlaps the item
N_THUMBS = 5             # close-ups per item
CROP_PX = 128            # close-up size, video pixels around the detection
CONTEXT_W = 480          # width of the whole-frame view
ADDED_ID_OFFSET = 2_000_000
LABELS = ("slug", "not", "unsure")


# --------------------------------------------------------------------------- collecting items

def read_tracks(path: Path) -> dict[tuple[int, int], list[tuple]]:
    """(cam, track_id) -> sorted [(frame, cx, cy, conf)] from a track.py csv."""
    tracks = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            cx = (float(r["x1"]) + float(r["x2"])) / 2
            cy = (float(r["y1"]) + float(r["y2"])) / 2
            tracks[(int(r["cam"]), int(r["track_id"]))].append((int(r["frame"]), cx, cy, float(r["conf"])))
    return {k: sorted(v) for k, v in tracks.items()}


def unmatched(dets: list[tuple], gt_cam: dict, dist: float) -> list[tuple]:
    """Detections on labelled frames that are farther than `dist` from every labelled slug."""
    out = []
    for d in dets:
        pts = gt_cam.get(d[0])
        if pts and all((d[1] - x) ** 2 + (d[2] - y) ** 2 > dist ** 2 for _, x, y, _ in pts):
            out.append(d)
    return out


def _cover(fp: list[tuple], item_dets: dict[int, tuple], dist: float) -> float:
    hit = sum(1 for f, x, y, _ in fp if f in item_dets
              and (x - item_dets[f][1]) ** 2 + (y - item_dets[f][2]) ** 2 <= dist ** 2)
    return hit / len(fp)


def _seeded(seed: list[dict]) -> dict:
    """Earlier review items as merge targets: (day, cam) -> [item copy with _dets]."""
    by_video = defaultdict(list)
    for it in seed:
        if it["kind"] == "false_alarm":
            by_video[(it["day"], int(it["cam"]))].append(
                {**it, "_seed": True, "_dets": {f: (f, x, y, 0.0) for f, x, y in it["dets"]}})
    return by_video


def collect_false_alarms(gt_dir: Path, splits: dict, track_dirs: dict[str, Path], dist: float,
                         min_fp: int = REVIEW_MIN_FP, seed: list[dict] = (), id_prefix: str = "fa") -> list[dict]:
    """Merge every model's unmatched tracks into review items, biggest first.

    `seed`: items from an earlier review round. A track that overlaps one of them joins it (already judged) and is
    not returned; only new items are, with ids `<id_prefix>:<video>:<cam>:<n>`, so earlier ids never change."""
    cands = []  # (n_fp, label, day, cam, tid, dets, fp)
    for label, d in track_dirs.items():
        for day in (load_json(Path(d) / "run.json", {}) or {}).get("days", {}):
            gt = load_gt(Path(gt_dir) / f"{safe(day)}.csv")
            for (cam, tid), dets in read_tracks(Path(d) / f"{safe(day)}.csv").items():
                fp = unmatched(dets, gt[cam], dist)
                if len(fp) >= min_fp:
                    cands.append((len(fp), label, day, cam, tid, dets, fp))
    cands.sort(key=lambda c: (-c[0], c[1], c[2], c[4]))
    items, by_video = [], _seeded(seed)
    new_count = defaultdict(int)
    for n_fp, label, day, cam, tid, dets, fp in cands:
        best = max(by_video[(day, cam)], key=lambda it: _cover(fp, it["_dets"], dist), default=None)
        if best is not None and _cover(fp, best["_dets"], dist) >= MERGE_COVER:
            if not best.get("_seed"):  # earlier items stay exactly as they were judged
                best["sources"].append(f"{label}:{tid}")
                for d in dets:
                    best["_dets"].setdefault(d[0], d)
            continue
        new_count[(day, cam)] += 1
        it = {"id": f"{id_prefix}:{day}:{cam}:{new_count[(day, cam)]}", "kind": "false_alarm", "day": day, "cam": cam,
              "split": split_of(splits, day, cam), "n_fp": n_fp, "sources": [f"{label}:{tid}"],
              "show": [list(d[:3]) for d in pick(fp, N_THUMBS)], "_dets": {d[0]: d for d in dets}}
        by_video[(day, cam)].append(it)
        items.append(it)
    for it in items:
        it["dets"] = [[f, round(x, 1), round(y, 1)] for f, x, y, _ in sorted(it.pop("_dets").values())]
    return items


def collect_pseudo(gt_dir: Path) -> list[dict]:
    """One item per pseudo-label track (gt/<video>_pseudo.csv), longest first."""
    items = []
    for path in sorted(Path(gt_dir).glob("*_pseudo.csv")):
        day = path.name[: -len("_pseudo.csv")]
        tracks = defaultdict(list)
        with open(path) as fh:
            for r in csv.DictReader(fh):
                tracks[(int(r["cam"]), int(r["gt_id"]))].append((int(r["frame"]), float(r["x"]), float(r["y"]), 0.0))
        for (cam, gid), pts in tracks.items():
            pts.sort()
            items.append({"id": f"ps:{day}:{cam}:{gid}", "kind": "pseudo", "day": day, "cam": cam, "split": "train",
                          "n_fp": len(pts), "sources": ["pseudo"], "gt_id": gid,
                          "show": [list(d[:3]) for d in pick(pts, N_THUMBS)]})
    items.sort(key=lambda it: -it["n_fp"])
    return items


def pick(dets: list, k: int) -> list:
    """k detections evenly spread over the track."""
    if len(dets) <= k:
        return list(dets)
    return [dets[int(round(i))] for i in np.linspace(0, len(dets) - 1, k)]


# --------------------------------------------------------------------------- thumbnails

def _close_up(img: np.ndarray, x: float, y: float, box: float) -> np.ndarray:
    import cv2
    h = CROP_PX // 2
    pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cx, cy = int(round(x)) + h, int(round(y)) + h
    crop = pad[cy - h: cy + h, cx - h: cx + h].copy()
    b = int(box / 2)
    cv2.rectangle(crop, (h - b, h - b), (h + b, h + b), (0, 255, 255), 1)
    return crop


def _context(img: np.ndarray, x: float, y: float, box: float) -> np.ndarray:
    import cv2
    s = CONTEXT_W / img.shape[1]
    small = cv2.resize(img, (CONTEXT_W, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    r = max(int(box * s), 6)
    cv2.rectangle(small, (int(x * s) - r, int(y * s) - r), (int(x * s) + r, int(y * s) + r), (0, 255, 255), 2)
    return small


def _jpg(img: np.ndarray, q: int) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def extract_thumbs(items: list[dict], data: Path, prof: dict, out: Path, quiet: bool = False) -> dict:
    """Write <out>/<item>.json = {"close": [b64 jpg...], "context": b64 jpg}, reading each video once in
    frame order. Items already done are skipped (resumable). Returns {"done", "missing_videos"}."""
    out.mkdir(parents=True, exist_ok=True)
    media = {d.day: d.media for d in find_days(data) if d.media}
    todo = defaultdict(list)  # day -> [(frame, item, idx, x, y)]
    for it in items:
        if (out / f"{safe(it['id'])}.json").exists():
            continue
        for i, (f, x, y) in enumerate(it["show"]):
            todo[it["day"]].append((int(f), it, i, x, y))
    missing, grid = [], tuple(prof["grid"])
    for n, (day, jobs) in enumerate(sorted(todo.items()), 1):
        if day not in media:
            missing.append(day)
            continue
        thumbs = defaultdict(lambda: {"close": [None] * N_THUMBS, "context": None})
        with Stack(media[day]) as st:
            for f, it, i, x, y in sorted(jobs, key=lambda j: j[0]):
                img = crop_cam(st.frame(f), it["cam"], grid)
                if img.ndim == 2:
                    img = np.repeat(img[..., None], 3, axis=2)
                t = thumbs[it["id"]]
                t["close"][i] = _jpg(_close_up(img, x, y, prof["box"]), 85)
                if i == len(it["show"]) // 2:
                    t["context"] = _jpg(_context(img, x, y, prof["box"]), 75)
                    t["context_frame"] = f
        for iid, t in thumbs.items():
            t["close"] = [c for c in t["close"] if c]
            save_json(out / f"{safe(iid)}.json", t)
        if not quiet:
            print(f"[{n}/{len(todo)}] {day}: {len(thumbs)} items")
    return {"done": sum(1 for it in items if (out / f"{safe(it['id'])}.json").exists()), "missing_videos": missing}


# --------------------------------------------------------------------------- decisions

def load_decisions(paths) -> dict[str, str]:
    """Merge decision files downloaded from the review pages (later files win)."""
    out = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        for k, v in (d.get("decisions", d) or {}).items():
            if v not in LABELS:
                raise ValueError(f"{p}: decision for {k} is {v!r}, expected one of {LABELS}")
            out[k] = v
    return out


def decisions_sha(decisions: dict) -> str:
    return hashlib.sha256(json.dumps(decisions, sort_keys=True).encode()).hexdigest()[:16]


def write_added(gt_dir: Path, items: list[dict], decisions: dict, dist: float) -> dict:
    """gt/<video>_added.csv: confirmed slugs' detections on labelled frames, away from existing labels."""
    per_day = defaultdict(list)
    for it in items:
        if it["kind"] == "false_alarm" and decisions.get(it["id"]) == "slug":
            per_day[it["day"]].append(it)
    counts = {}
    for path in Path(gt_dir).glob("*_added.csv"):
        path.unlink()  # decisions may have changed: rebuild from scratch
    for day, its in per_day.items():
        gt = load_gt(Path(gt_dir) / f"{safe(day)}.csv")
        rows = []
        for k, it in enumerate(its, 1):
            for f, x, y in it["dets"]:
                pts = gt[it["cam"]].get(f)
                if pts and all((x - gx) ** 2 + (y - gy) ** 2 > dist ** 2 for _, gx, gy, _ in pts):
                    rows.append({"cam": it["cam"], "frame": f, "gt_id": ADDED_ID_OFFSET + k, "x": x, "y": y,
                                 "clicked": 0, "track": -1})
        with open(Path(gt_dir) / f"{safe(day)}_added.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["cam", "frame", "gt_id", "x", "y", "clicked", "track"])
            w.writeheader()
            w.writerows(rows)
        counts[day] = {"slugs": len(its), "points": len(rows)}
    return counts


def filter_pseudo(gt_dir: Path, decisions: dict, keep_unreviewed: bool = True) -> dict:
    """Keep only pseudo tracks marked "slug" (and, if `keep_unreviewed`, tracks nobody looked at).
    Run after pseudolabel.py, which rewrites gt/<video>_pseudo.csv each time."""
    kept = dropped = unreviewed = 0
    for path in sorted(Path(gt_dir).glob("*_pseudo.csv")):
        day = path.name[: -len("_pseudo.csv")]
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        out, seen = [], {}
        for r in rows:
            key = f"ps:{day}:{r['cam']}:{r['gt_id']}"
            d = decisions.get(key)
            keep = d == "slug" or (d is None and keep_unreviewed)
            if key not in seen:
                seen[key] = keep
                kept += keep and d is not None
                dropped += not keep
                unreviewed += d is None
            if keep:
                out.append(r)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["cam", "frame", "gt_id", "x", "y", "clicked", "track"])
            w.writeheader()
            w.writerows(out)
    return {"kept_reviewed": kept, "dropped": dropped, "unreviewed": unreviewed, "keep_unreviewed": keep_unreviewed}


# --------------------------------------------------------------------------- build / apply

def run_build(work, data, gt_from, track_dirs: dict[str, Path], profile=None, pages=("val", "test", "train"),
              min_fp: int = REVIEW_MIN_FP, thumbs_dir=None, quiet: bool = False, previous=None,
              round_no: int = 2) -> dict:
    """Collect items, copy the labels and tracks they came from, cut thumbnails, write one HTML page per split.

    `previous`: an earlier review folder (its review_items.json, gt/ and tracks/). Then this is a follow-up round
    for new models: every earlier item keeps its id and decision, tracks that overlap an earlier item are not shown
    again, and only new items (ids fa<round>:...) go on pages named <split><round> (e.g. review_val2.html). The
    saved review_items.json holds old + new items, so `apply` takes the old and new decision files together."""
    work, gt_from = Path(work), Path(gt_from)
    prev_items = []
    if previous is not None:
        previous = Path(previous)
        meta_prev = load_json(previous / "review_items.json")
        if meta_prev is None:
            raise SystemExit(f"{previous}/review_items.json missing: --previous must be an earlier review folder")
        prev_items = meta_prev["items"]
        min_fp = meta_prev.get("min_fp", min_fp)
        for d in sorted(p for p in (previous / "tracks").iterdir() if (p / "run.json").exists()):
            if d.name not in track_dirs:  # keep the earlier models, so apply rescores all of them
                shutil.copytree(d, work / "tracks" / d.name, dirs_exist_ok=True)
    prof = get_profile(profile or load_json(gt_from / "meta.json", {}).get("profile") or "hermissenda_mp4")
    splits = load_json(gt_from / "splits.json")
    if splits is None:
        raise SystemExit(f"{gt_from}/splits.json missing: --gt-from must be a pipeline work folder")
    (work / "gt").mkdir(parents=True, exist_ok=True)
    for name in ("splits.json", "meta.json"):
        if (gt_from / name).exists():
            shutil.copy2(gt_from / name, work / name)
    for p in (gt_from / "gt").iterdir():  # labels + unlabelled-zone files
        if p.is_file() and not p.name.endswith("_added.csv"):
            shutil.copy2(p, work / "gt" / p.name)
    for label, d in track_dirs.items():  # copies, so `apply` can rescore without the original runs
        dst = work / "tracks" / label
        if Path(d).resolve() != dst.resolve():
            shutil.copytree(d, dst, dirs_exist_ok=True)
    tracks = {label: work / "tracks" / label for label in track_dirs}
    if prev_items:
        new = collect_false_alarms(work / "gt", splits, tracks, prof["match_dist"], min_fp, seed=prev_items,
                                   id_prefix=f"fa{round_no}")
        items = [it for it in new if it["split"] in pages]
        save_json(work / "review_items.json", {"min_fp": min_fp, "dist": prof["match_dist"],
                                               "rounds": {"previous": len(prev_items), f"round{round_no}": len(items)},
                                               "items": prev_items + items})
    else:
        items = collect_false_alarms(work / "gt", splits, tracks, prof["match_dist"], min_fp)
        items = [it for it in items if it["split"] in pages] + (collect_pseudo(work / "gt") if "train" in pages else [])
        save_json(work / "review_items.json", {"min_fp": min_fp, "dist": prof["match_dist"], "items": items})
    thumbs_dir = Path(thumbs_dir) if thumbs_dir else work / "thumbs"
    th = extract_thumbs(items, Path(data), prof, thumbs_dir, quiet=quiet)
    written = {}
    for page in pages:
        its = [it for it in items if it["split"] == page]
        if its:
            name = f"{page}{round_no}" if prev_items else page
            written[name] = str(write_page(work / f"review_{name}.html", name, its, thumbs_dir))
    summary = {"items": {p: sum(it["split"] == p for it in items) for p in pages}, "thumbs": th, "pages": written}
    if not quiet:
        print(json.dumps(summary, indent=1))
    return summary


def run_apply(work, decision_files, keep_unreviewed: bool = True, rescore: bool = True, quiet: bool = False) -> dict:
    """Write gt/<video>_added.csv, filter the pseudo-labels, and rescore every tracks/<label> folder."""
    work = Path(work)
    meta = load_json(work / "review_items.json")
    if meta is None:
        raise SystemExit(f"{work}/review_items.json missing: run `review.py build` first")
    decisions = load_decisions(decision_files)
    items = meta["items"]
    known = {it["id"] for it in items}
    unknown = sorted(set(decisions) - known)
    added = write_added(work / "gt", items, decisions, meta["dist"])
    pseudo = filter_pseudo(work / "gt", decisions, keep_unreviewed)
    tally = defaultdict(lambda: defaultdict(int))
    for it in items:
        tally[it["split"]][decisions.get(it["id"], "unreviewed")] += 1
    report = {"decisions_sha": decisions_sha(decisions), "tally": {k: dict(v) for k, v in tally.items()},
              "unknown_ids": unknown[:20], "added": added, "pseudo": pseudo, "scores": []}
    if rescore:
        for d in sorted(p for p in (work / "tracks").iterdir() if (p / "run.json").exists()):
            for corrected in (False, True):
                m = evaluate(work, d, quiet=True, save=False, added_labels=corrected)
                report["scores"].append({"tracks": d.name, "labels": "corrected" if corrected else "original",
                                         **{k: m[k] for k in ("IDF1", "IDR", "MOTA", "precision", "recall",
                                                              "click_recall", "id_switches") if k in m}})
    save_json(work / "review_report.json", report)
    if not quiet:
        print(json.dumps({k: v for k, v in report.items() if k != "scores"}, indent=1))
        for s in report["scores"]:
            print(f"{s['tracks']:<28} {s['labels']:<9} IDF1 {s['IDF1']:.3f}  IDR {s['IDR']:.3f}  "
                  f"P {s['precision']:.3f}  R {s['recall']:.3f}  MOTA {s['MOTA']:.3f}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--work", required=True, type=Path)
    b.add_argument("--data", required=True, type=Path)
    b.add_argument("--gt-from", required=True, type=Path, help="pipeline work folder with gt/ and splits.json")
    b.add_argument("--tracks", nargs="+", required=True, help="label=tracks_folder (each has run.json)")
    b.add_argument("--pages", nargs="+", default=["val", "test", "train"])
    b.add_argument("--min-fp", type=int, default=REVIEW_MIN_FP)
    b.add_argument("--previous", type=Path, help="earlier review folder: follow-up round, only new items shown")
    b.add_argument("--round", type=int, default=2, dest="round_no")
    a = sub.add_parser("apply")
    a.add_argument("--work", required=True, type=Path)
    a.add_argument("--decisions", nargs="+", required=True, type=Path)
    a.add_argument("--drop-unreviewed", action="store_true", help="also drop pseudo tracks nobody reviewed")
    args = ap.parse_args()
    if args.cmd == "build":
        dirs = {}
        for t in args.tracks:
            label, _, path = t.partition("=")
            if not path:
                raise SystemExit(f"--tracks expects label=folder, got {t!r}")
            dirs[label] = Path(path)
        run_build(args.work, args.data, args.gt_from, dirs, pages=tuple(args.pages), min_fp=args.min_fp,
                  previous=args.previous, round_no=args.round_no)
    else:
        run_apply(args.work, args.decisions, keep_unreviewed=not args.drop_unreviewed)


if __name__ == "__main__":
    main()
