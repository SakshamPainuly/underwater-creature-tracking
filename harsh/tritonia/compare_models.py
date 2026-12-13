"""Is one model really better than another on val? A paired bootstrap over the videos.

    python tritonia/compare_models.py --work <review folder> --tracks v2_selftrain_val v2_yolo26_val

The review folder is one that `review.py apply` has run in: its gt/ holds the corrected labels (<video>_added.csv)
and its tracks/<label>/ holds each model's val tracks. Every resample draws the val videos with replacement
and scores BOTH models on the same draw, so the spread is of the gap between them. Training-seed noise is not
included (each model was trained once), so treat a gap near the interval's edge with care.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import get_profile, load_json, safe
from evaluate import filter_zones, load_gt, load_pred, merge_added, score_sequence

N_RESAMPLES = 5000


def per_video_counts(work: Path, tracks: Path, dist: float) -> dict[str, dict]:
    """video -> raw counts (gt, pred, tp, idtp, ...) on labelled frames, corrected labels, zones ignored."""
    run = load_json(tracks / "run.json")
    if run is None:
        raise SystemExit(f"{tracks}/run.json missing")
    out = {}
    for day, info in run["days"].items():
        gt = load_gt(work / "gt" / f"{safe(day)}.csv")
        merge_added(gt, work / "gt" / f"{safe(day)}_added.csv")
        pr = load_pred(tracks / f"{safe(day)}.csv")
        zones = (load_json(work / "gt" / f"{safe(day)}_zones.json", {}) or {}).get("zones", [])
        processed = list(range(1, info["frames"] + 1, run["frame_step"]))
        totals = defaultdict(int)
        for cam in info.get("cams", [0]):
            labelled = [f for f in processed if f in gt[cam]]
            prf, _ = filter_zones(gt[cam], pr[cam], zones, cam, processed, dist)
            for k, v in score_sequence(gt[cam], prf, labelled, dist).items():
                totals[k] += v
        out[day] = dict(totals)
    return out


def metrics(counts: dict[str, dict], videos) -> dict[str, float]:
    c = defaultdict(int)
    for v in videos:
        for k, x in counts[v].items():
            c[k] += x
    return {"IDF1": 2 * c["idtp"] / (c["gt"] + c["pred"]), "IDR": c["idtp"] / c["gt"],
            "precision": c["tp"] / c["pred"], "recall": c["tp"] / c["gt"]}


def paired_bootstrap(a: dict, b: dict, key: str, n: int = N_RESAMPLES, seed: int = 0) -> dict:
    """Gap b - a in `key`, with a 95% interval and P(gap <= 0) over resampled video sets."""
    videos = sorted(set(a) & set(b))
    if len(videos) < 2:
        raise SystemExit("need at least 2 videos scored by both models")
    rng = np.random.default_rng(seed)
    gaps = np.array([metrics(b, s)[key] - metrics(a, s)[key]
                     for s in (list(rng.choice(videos, size=len(videos), replace=True)) for _ in range(n))])
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"gap": metrics(b, videos)[key] - metrics(a, videos)[key], "lo": float(lo), "hi": float(hi),
            "sd": float(gaps.std()), "p_not_better": float(np.mean(gaps <= 0)), "videos": len(videos)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--tracks", nargs="+", required=True, help="labels of tracks/<label> folders; first = baseline")
    args = ap.parse_args()
    dist = get_profile(load_json(args.work / "meta.json", {}).get("profile") or "hermissenda_mp4")["match_dist"]
    counts = {t: per_video_counts(args.work, args.work / "tracks" / t, dist) for t in args.tracks}
    for t, c in counts.items():
        print(f"{t:<30}", "  ".join(f"{k} {v:.3f}" for k, v in metrics(c, sorted(c)).items()))
    base = args.tracks[0]
    for t in args.tracks[1:]:
        for key in ("IDF1", "precision"):
            r = paired_bootstrap(counts[base], counts[t], key)
            print(f"{t} - {base} {key}: {r['gap']:+.3f}  95% [{r['lo']:+.3f}, {r['hi']:+.3f}]  sd {r['sd']:.3f}  "
                  f"P(gap<=0) {r['p_not_better']:.3f}  ({r['videos']} videos)")


if __name__ == "__main__":
    main()
