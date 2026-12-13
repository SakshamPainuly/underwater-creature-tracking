"""Label-independent image condition tags used to slice evaluation results.

Each image gets descriptive statistics computed from its raw pixels (read-only),
excluding the edge-connected black housing border:

* luminance  - mean Rec.601 luma of visible pixels (0-255)
* contrast   - standard deviation of that luma (RMS contrast)
* r/g/b mean - channel means of visible pixels
* border     - fraction of the frame that is edge-connected near-black (<= 8)

Tags (fixed rules; percentile cut-offs are computed on train+val images only, so
test pixels never influence the definitions):

* dark          luminance below the train+val 25th percentile
* low_contrast  contrast below the train+val 25th percentile
* red_lit       red mean exceeds green mean (red-light footage)
* border_heavy  more than 2% of the frame is edge-connected black housing border
                (fixed; most frames have almost none, ~10% exceed 2%)
* crowded       6 or more annotated lobsters (uses labels; descriptive only)

Box-size bins use sqrt(box area) in original pixels: small < 100, medium 100-200,
large >= 200. These are dataset-specific bins, not COCO area ranges. "Low contrast"
is a statistic, not a measurement of physical turbidity.

    python -m underwater_lobster.conditions
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .canonical import IMAGE_DATA, OUT, load

THUMB = (480, 270)
SIZE_BINS = (("small", 0, 100), ("medium", 100, 200), ("large", 200, float("inf")))
CROWDED_MIN_BOXES = 6
BORDER_HEAVY = 0.02


def image_stats(path: Path) -> dict:
    import cv2
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"Cannot decode {path}")
    small = cv2.resize(im, THUMB, interpolation=cv2.INTER_AREA)
    dark = (small.max(axis=2) <= 8).astype(np.uint8)
    _, comp = cv2.connectedComponents(dark, connectivity=8)
    edge = np.unique(np.concatenate([comp[0], comp[-1], comp[:, 0], comp[:, -1]]))
    edge = edge[edge != 0]
    border = (dark > 0) & np.isin(comp, edge)
    vis = small[~border].astype(np.float64)
    if not len(vis):
        vis = small.reshape(-1, 3).astype(np.float64)
    b, g, r = vis[:, 0], vis[:, 1], vis[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return dict(luminance=float(y.mean()), contrast=float(y.std()),
                r_mean=float(r.mean()), g_mean=float(g.mean()), b_mean=float(b.mean()),
                border=float(border.mean()))


def size_bin(box, width, height) -> str:
    s = (box[2] * width * box[3] * height) ** 0.5
    return next(name for name, lo, hi in SIZE_BINS if lo <= s < hi)


def build(out: Path = OUT, image_data: Path = IMAGE_DATA, reuse: bool = True) -> dict:
    """Compute tags. With reuse=True, pixel statistics already in conditions.json
    are reused (they depend only on the raw pixels, which are never modified)."""
    records = load(out)
    old = {}
    if reuse and (Path(out) / "conditions.json").exists():
        old = {k: {m: v[m] for m in ("luminance", "contrast", "r_mean", "g_mean", "b_mean", "border")}
               for k, v in load_conditions(out)["images"].items()}
    stats = {}
    for i, r in enumerate(records, 1):
        stats[r["id"]] = old.get(r["id"]) or image_stats(image_data / r["image"])
        if i % 500 == 0:
            print(f"{i}/{len(records)}", flush=True)
    ref = [stats[r["id"]] for r in records if r["split"] != "test"]
    cut = dict(
        dark_luminance=float(np.percentile([s["luminance"] for s in ref], 25)),
        low_contrast=float(np.percentile([s["contrast"] for s in ref], 25)),
        border_heavy=BORDER_HEAVY,
    )
    rows = {}
    for r in records:
        s = stats[r["id"]]
        tags = []
        if s["luminance"] < cut["dark_luminance"]:
            tags.append("dark")
        if s["contrast"] < cut["low_contrast"]:
            tags.append("low_contrast")
        if s["r_mean"] > s["g_mean"]:
            tags.append("red_lit")
        if s["border"] > cut["border_heavy"]:
            tags.append("border_heavy")
        if len(r["boxes"]) >= CROWDED_MIN_BOXES:
            tags.append("crowded")
        rows[r["id"]] = dict(**{k: round(v, 4) for k, v in s.items()}, tags=tags,
                             box_sizes=[size_bin(b, r["width"], r["height"]) for b in r["boxes"]])
    result = dict(version="conditions-v1", thumb=THUMB, cutoffs=cut,
                  cutoff_source="dark/low_contrast: train+val 25th percentiles; border_heavy: fixed", crowded_min_boxes=CROWDED_MIN_BOXES,
                  size_bins={n: [lo, None if hi == float("inf") else hi] for n, lo, hi in SIZE_BINS},
                  images=rows)
    (Path(out) / "conditions.json").write_text(json.dumps(result, indent=1))
    return result


def load_conditions(out: Path = OUT) -> dict:
    return json.loads((Path(out) / "conditions.json").read_text())


if __name__ == "__main__":
    from collections import Counter
    res = build()
    recs = {r["id"]: r for r in load()}
    table = Counter()
    for i, row in res["images"].items():
        for t in row["tags"]:
            table[(recs[i]["split"], t)] += 1
    print(json.dumps(res["cutoffs"], indent=2))
    for t in ("dark", "low_contrast", "red_lit", "border_heavy", "crowded"):
        print(t, {s: table[(s, t)] for s in ("train", "val", "test")})
