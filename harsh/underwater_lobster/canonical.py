"""Canonical deployment-grouped split (v1) and grouped cross-validation folds.

This is the single split definition for every detection experiment. It reproduces
exactly the assignment already used by the Kaggle notebooks
(`kaggle/prepare_dataset.py`) and the raw-augmentation export
(`underwater_lobster/augmentation.py`):

* group = filename prefix through the 8-digit date (station + deployment day),
* sorted groups shuffled with random.Random(42),
* first round(0.15 * groups) -> test, next round(0.15 * groups) -> val, rest -> train.

On top of that it adds K grouped folds over the train+val groups only. Test
groups never enter a fold. Folds are balanced greedily on images, boxes and
negative frames, deterministically.

Raw images and labels are only read. Outputs go to artifacts/canonical_v1/.

    python -m underwater_lobster.canonical build
    python -m underwater_lobster.canonical verify
    python -m underwater_lobster.canonical yolo-view --fold holdout --images DIR --labels DIR --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DATA = ROOT / "AI Lobster Training Dataset" / "Image Data"
OUT = ROOT / "artifacts" / "canonical_v1"
VERSION = "canonical-v1"
SEED = 42
K_FOLDS = 5
GROUP_RE = re.compile(r"^(.+?_\d{8})(?:_|$)")

# Where each source set lives, relative to IMAGE_DATA.
SOURCES = {
    "set100": ("Set 100", "Set 100"),
    "set2000": ("Set 2000/batch_2 (2k - imgOnly)", "Set 2000/batch_2_2k_labels"),
}
# Set 2000 frames without a label file are treated as negatives because the
# dataset notes say so. This is an assumption until the annotation audit confirms it.
ASSUMED_NEGATIVE_SOURCES = {"set2000"}


def group_key(stem: str) -> str:
    m = GROUP_RE.match(stem)
    if not m:
        raise ValueError(f"Cannot determine deployment group: {stem}")
    return m.group(1)


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG: {path}")
    return struct.unpack(">II", head[16:24])


def parse_yolo(text: str, name: str) -> list[list[float]]:
    boxes = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        f = line.split()
        if len(f) != 5:
            raise ValueError(f"{name}:{n}: expected 5 fields")
        c, x, y, w, h = int(f[0]), *map(float, f[1:])
        if c != 0 or w <= 0 or h <= 0:
            raise ValueError(f"{name}:{n}: invalid class or size")
        tol = 1e-6  # source labels are rounded to six decimals
        if x - w / 2 < -tol or y - h / 2 < -tol or x + w / 2 > 1 + tol or y + h / 2 > 1 + tol:
            raise ValueError(f"{name}:{n}: box outside image")
        boxes.append([x, y, w, h])
    return boxes


def discover(image_data: Path = IMAGE_DATA, fallback: dict | None = None) -> list[dict]:
    """Read every labelled-dataset image and its YOLO label (read-only).

    `fallback` maps image id -> boxes from an earlier audit; it is used only when a
    label file exists but cannot be read right now (e.g. an iCloud placeholder).
    Such rows are marked label_read="audit_reference" with no label hash.
    """
    records = []
    for source, (img_dir, lab_dir) in SOURCES.items():
        img_root, lab_root = image_data / img_dir, image_data / lab_dir
        if not img_root.is_dir():
            raise FileNotFoundError(f"Missing image folder: {img_root}")
        labels = {p.stem: p for p in lab_root.glob("*.txt")}
        images = sorted(img_root.glob("*.png"))
        stray = set(labels) - {p.stem for p in images}
        if stray:
            raise ValueError(f"{len(stray)} labels without images in {lab_root}")
        for img in images:
            lab = labels.get(img.stem)
            how = "raw"
            if lab is not None:
                try:
                    text = lab.read_text()
                    boxes = parse_yolo(text, lab.name)
                    label_sha = hashlib.sha256(text.encode()).hexdigest()
                except OSError:
                    if not fallback or img.stem not in fallback:
                        raise
                    boxes, label_sha, how = fallback[img.stem], None, "audit_reference"
                status = "positive" if boxes else "verified_negative"
            elif source in ASSUMED_NEGATIVE_SOURCES:
                boxes, status, label_sha, how = [], "assumed_negative", None, "no_label_file"
            else:
                raise ValueError(f"Unlabelled image in a fully labelled set: {img}")
            w, h = png_size(img)
            records.append(dict(
                id=img.stem, source=source, group=group_key(img.stem),
                image=str(img.relative_to(image_data)),
                label=str(lab.relative_to(image_data)) if lab else None,
                label_sha256=label_sha, label_read=how, width=w, height=h,
                label_status=status, boxes=boxes))
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate image stems across sources")
    return records


def assign_splits(groups, seed: int = SEED) -> dict[str, str]:
    order = sorted(set(groups))
    if len(order) < 3:
        raise ValueError("Need at least three groups")
    random.Random(seed).shuffle(order)
    n = max(1, round(0.15 * len(order)))
    return {g: "test" if i < n else "val" if i < 2 * n else "train" for i, g in enumerate(order)}


def assign_folds(records, split: dict[str, str], k: int = K_FOLDS, seed: int = SEED,
                 restarts: int = 200) -> dict[str, int]:
    """Balanced grouped folds over train+val groups (test excluded).

    Minimises the squared deviation of each fold's share of images, boxes and
    negative frames from 1/k, using seeded random restarts plus single-group
    moves and pairwise swaps. Deterministic for a given seed and group list.
    """
    stats = defaultdict(lambda: [0, 0, 0])  # images, boxes, negatives
    for r in records:
        if split[r["group"]] == "test":
            continue
        s = stats[r["group"]]
        s[0] += 1
        s[1] += len(r["boxes"])
        s[2] += not r["boxes"]
    groups = sorted(stats)
    totals = [max(1, sum(stats[g][i] for g in groups)) for i in range(3)]
    share = {g: [stats[g][i] / totals[i] for i in range(3)] for g in groups}

    def cost(assign):
        load = [[0.0] * 3 for _ in range(k)]
        for g, f in assign.items():
            for i in range(3):
                load[f][i] += share[g][i]
        return sum((x - 1 / k) ** 2 for row in load for x in row)

    rng = random.Random(seed)
    best, best_cost = None, float("inf")
    for _ in range(restarts):
        order = groups[:]
        rng.shuffle(order)
        assign = {g: i % k for i, g in enumerate(order)}
        current = cost(assign)
        improved = True
        while improved:
            improved = False
            for g in groups:  # move one group
                for f in range(k):
                    if f == assign[g]:
                        continue
                    old = assign[g]
                    assign[g] = f
                    if sum(v == old for v in assign.values()) and (c := cost(assign)) < current - 1e-12:
                        current, improved = c, True
                    else:
                        assign[g] = old
            for i, a in enumerate(groups):  # swap two groups
                for b in groups[i + 1:]:
                    if assign[a] == assign[b]:
                        continue
                    assign[a], assign[b] = assign[b], assign[a]
                    if (c := cost(assign)) < current - 1e-12:
                        current, improved = c, True
                    else:
                        assign[a], assign[b] = assign[b], assign[a]
        if current < best_cost - 1e-12:
            best, best_cost = dict(assign), current
    # Number folds by their alphabetically first group so labels are stable.
    names = sorted(range(k), key=lambda f: min(g for g in groups if best[g] == f))
    relabel = {old: new for new, old in enumerate(names)}
    return {g: relabel[f] for g, f in best.items()}


def build(image_data: Path = IMAGE_DATA, out: Path = OUT, records=None) -> dict:
    records = records if records is not None else discover(image_data)
    split = assign_splits(r["group"] for r in records)
    fold = assign_folds(records, split)
    for r in records:
        r["split"] = split[r["group"]]
        r["fold"] = fold.get(r["group"])  # None for test
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for g in sorted(split):
        rows = [r for r in records if r["group"] == g]
        groups[g] = dict(split=split[g], fold=fold.get(g), images=len(rows),
                         boxes=sum(len(r["boxes"]) for r in rows),
                         negatives=sum(not r["boxes"] for r in rows),
                         site=g.split("_")[1], year=g[-8:-4])

    def tally(rows):
        return dict(images=len(rows), groups=len({r["group"] for r in rows}),
                    boxes=sum(len(r["boxes"]) for r in rows),
                    negatives=sum(not r["boxes"] for r in rows),
                    assumed_negatives=sum(r["label_status"] == "assumed_negative" for r in rows))

    summary = dict(
        version=VERSION, seed=SEED, k_folds=K_FOLDS,
        group_rule="filename prefix through the 8-digit date: ^(.+?_\\d{8})(?:_|$)",
        split_rule="sorted groups, random.Random(42).shuffle, first round(0.15n) test, next round(0.15n) val",
        fold_rule=("train+val groups only; seeded (42) search minimising squared deviation of each fold's "
                   "image/box/negative share from 1/k; test excluded"),
        splits={s: tally([r for r in records if r["split"] == s]) for s in ("train", "val", "test")},
        folds={f: tally([r for r in records if r["fold"] == f]) for f in range(K_FOLDS)},
        content_fingerprint=hashlib.sha256(json.dumps(
            [(r["id"], r["group"], r["split"], r["fold"], r["boxes"]) for r in records]
        ).encode()).hexdigest(),
    )
    (out / "images.json").write_text(json.dumps(records, indent=1))
    (out / "groups.json").write_text(json.dumps(groups, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out / "images.csv").open("w") as f:
        f.write("id,source,group,split,fold,width,height,n_boxes,label_status\n")
        for r in records:
            f.write(f"{r['id']},{r['source']},{r['group']},{r['split']},"
                    f"{'' if r['fold'] is None else r['fold']},{r['width']},{r['height']},"
                    f"{len(r['boxes'])},{r['label_status']}\n")
    return summary


def load(out: Path = OUT) -> list[dict]:
    return json.loads((Path(out) / "images.json").read_text())


def partition(records, fold="holdout") -> dict[str, list[dict]]:
    """Return train/val/test rows for 'holdout' (canonical split) or a fold index 0..K-1."""
    test = [r for r in records if r["split"] == "test"]
    if fold == "holdout":
        return dict(train=[r for r in records if r["split"] == "train"],
                    val=[r for r in records if r["split"] == "val"], test=test)
    fold = int(fold)
    pool = [r for r in records if r["split"] != "test"]
    return dict(train=[r for r in pool if r["fold"] != fold],
                val=[r for r in pool if r["fold"] == fold], test=test)


def yolo_view(records, fold, images_dir: Path, labels_dir: Path | None, out: Path,
              include_test: bool = False) -> Path:
    """Create an Ultralytics dataset view of symlinks (originals untouched).

    images_dir/labels_dir are searched recursively by file stem, so this works with
    the original layout, a Kaggle input dataset, or an enhanced copy that keeps
    original stems. Negatives get empty label files written inside `out` only.
    Refuses to reuse a non-empty `out` so stale links can never leak across splits.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new directory")
    imgs = {p.stem: p for p in Path(images_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
    labs = {p.stem: p for p in Path(labels_dir).rglob("*.txt")} if labels_dir else {}
    parts = partition(records, fold)
    names = ["train", "val"] + (["test"] if include_test else [])
    for name in names:
        (out / "images" / name).mkdir(parents=True)
        (out / "labels" / name).mkdir(parents=True)
        for r in parts[name]:
            src = imgs.get(r["id"])
            if src is None:
                raise FileNotFoundError(f"Image for {r['id']} not found under {images_dir}")
            (out / "images" / name / src.name).symlink_to(src.resolve())
            dst = out / "labels" / name / f"{r['id']}.txt"
            if r["boxes"]:
                if r["id"] not in labs:
                    raise FileNotFoundError(f"Label for {r['id']} not found under {labels_dir}")
                dst.symlink_to(labs[r["id"]].resolve())
            else:
                dst.write_text("")
    yaml = out / "data.yaml"
    lines = [f"path: {out.resolve()}", "train: images/train", "val: images/val"]
    if include_test:
        lines.append("test: images/test")
    yaml.write_text("\n".join(lines + ["nc: 1", "names: [lobster]", f"# {VERSION} fold={fold}", ""]))
    return yaml


def verify(out: Path = OUT, image_data: Path = IMAGE_DATA, reference: Path | None = None) -> dict:
    """Re-derive the split from the raw files and cross-check against earlier artifacts."""
    saved = load(out)
    report = dict(images=len(saved))
    by_id = {r["id"]: r for r in saved}
    # 1. Re-derive split deterministically from the saved group list.
    again = assign_splits(r["group"] for r in saved)
    report["split_rederived"] = all(again[r["group"]] == r["split"] for r in saved)
    # 2. No group or identical stem crosses splits; folds exclude test.
    gs = defaultdict(set)
    for r in saved:
        gs[r["group"]].add((r["split"], r["fold"]))
    report["groups_disjoint"] = all(len(v) == 1 for v in gs.values())
    report["test_has_no_fold"] = all(r["fold"] is None for r in saved if r["split"] == "test")
    report["folds_rederived"] = assign_folds(saved, again) == {r["group"]: r["fold"] for r in saved if r["fold"] is not None}
    # 3. Agreement with the raw-augmentation audit (same split, same boxes).
    ref = reference or (ROOT / "artifacts" / "raw_augmentation_v1" / "sources.json")
    if Path(ref).exists():
        src = json.loads(Path(ref).read_text())
        mism_split = [s["id"] for s in src if by_id.get(s["id"], {}).get("split") != s["split"]]

        def same_boxes(a, b):
            return len(a) == len(b) and all(abs(u - v) <= 1e-7 for x, y in zip(a, b) for u, v in zip(x, y))

        mism_box = [s["id"] for s in src if s["id"] not in by_id
                    or not same_boxes([b[1:] for b in s["boxes"]], by_id[s["id"]]["boxes"])]
        report["augmentation_reference"] = dict(images=len(src), missing_here=len(set(by_id) ^ {s["id"] for s in src}),
                                                split_mismatches=len(mism_split),
                                                box_mismatches=len(mism_box), examples=(mism_split + mism_box)[:5])
    # 4. Re-read whatever raw labels are readable now and compare.
    readable = unreadable = changed = 0
    for r in saved:
        if not r["label"] or not r["label_sha256"]:
            continue
        try:
            text = (image_data / r["label"]).read_text()
        except OSError:
            unreadable += 1
            continue
        readable += 1
        changed += hashlib.sha256(text.encode()).hexdigest() != r["label_sha256"]
    report["raw_labels"] = dict(hashed_at_build=sum(bool(r["label_sha256"]) for r in saved),
                                read_via_audit_reference=sum(r.get("label_read") == "audit_reference" for r in saved),
                                rechecked_now=readable, unreadable_now=unreadable, changed_since_build=changed)
    report["passed"] = (report["split_rederived"] and report["folds_rederived"] and report["groups_disjoint"]
                        and report["test_has_no_fold"]
                        and changed == 0 and report.get("augmentation_reference", {}).get("split_mismatches", 0) == 0
                        and report.get("augmentation_reference", {}).get("box_mismatches", 0) == 0)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, default=OUT)
    b.add_argument("--from-reference", type=Path,
                   help="audited sources.json used only for label files that cannot be read right now")
    v = sub.add_parser("verify")
    v.add_argument("--out", type=Path, default=OUT)
    y = sub.add_parser("yolo-view")
    y.add_argument("--canonical", type=Path, default=OUT)
    y.add_argument("--fold", default="holdout")
    y.add_argument("--images", type=Path, required=True)
    y.add_argument("--labels", type=Path)
    y.add_argument("--out", type=Path, required=True)
    y.add_argument("--include-test", action="store_true")
    a = p.parse_args()
    if a.cmd == "build":
        fallback = None
        if a.from_reference:
            fallback = {r["id"]: r["boxes"] for r in records_from_reference(a.from_reference)}
        print(json.dumps(build(out=a.out, records=discover(IMAGE_DATA, fallback)), indent=2))
    elif a.cmd == "verify":
        print(json.dumps(verify(a.out), indent=2))
    else:
        print(yolo_view(load(a.canonical), a.fold, a.images, a.labels, a.out, a.include_test))


def records_from_reference(path: Path) -> list[dict]:
    """Records from the audited raw-augmentation sources.json (labels already read there)."""
    rows = []
    for s in json.loads(Path(path).read_text()):
        rel = s["image"].split("Image Data/", 1)[1]
        lab = s["label"].split("Image Data/", 1)[1] if s.get("label") else None
        rows.append(dict(
            id=s["id"], source="set100" if rel.startswith("Set 100/") else "set2000",
            group=group_key(s["id"]), image=rel, label=lab, label_sha256=None,
            width=s["width"], height=s["height"],
            label_status="positive" if s["boxes"] else ("assumed_negative" if not lab else "verified_negative"),
            boxes=[b[1:] for b in s["boxes"]]))
    return rows


if __name__ == "__main__":
    main()
