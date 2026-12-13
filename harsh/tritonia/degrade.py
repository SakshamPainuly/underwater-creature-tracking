"""Step 6: the professor's question - how bad can the imagery get before tracking fails?

    python tritonia/degrade.py --work D:/tritonia_work --weights .../best.pt --split val

Re-runs tracking with the video made progressively worse (blur, noise, lower resolution,
lower contrast, JPEG compression, fewer frames) and scores each level. The detector is
the one trained on clean video. Writes <work>/degrade/<split>_<tracker>/curves.csv and curves.png.

v2: a level is only re-tracked when its weights or settings changed, and is always
re-scored, so changing the match radius never leaves stale numbers.

Each level is a full tracking pass over every day in the split, so this is the slowest
step: try --max-frames 600 first to see the timing.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import get_profile, load_json, save_json
from evaluate import evaluate
from track import TRACKER_CHOICES, run_is_current, run_tracking

LEVELS = {
    "blur": [0, 1, 2, 3, 5, 8],              # Gaussian sigma, px
    "noise": [0, 5, 10, 20, 40, 60],         # noise std, grey levels
    "downscale": [1, 1.5, 2, 3, 4, 6],       # resolution divided by
    "contrast": [1, 0.7, 0.5, 0.3, 0.15, 0.08],  # fraction of contrast kept
    "jpeg": [100, 50, 30, 15, 8, 4],         # JPEG quality
    "frame_step": [1, 2, 4, 8, 16, 32],      # x the profile's tracking step (TIF: 15 s, video: 5 s per step)
}
BASELINE = {"blur": 0, "noise": 0, "downscale": 1, "contrast": 1, "jpeg": 100, "frame_step": 1}
METRICS = ["IDF1", "MOTA", "recall", "precision", "click_recall", "id_switches"]


def run_degrade(work, weights, data=None, split="val", kinds=None, dist=None, device="0", imgsz=None, max_frames=None,
                tracker="bytetrack", deadline=None, track_filter=None):
    """deadline: a time.time() value; levels not yet tracked when it passes are left for the
    next run (finished levels are reused), so a Kaggle session can stop cleanly before 12 h."""
    import time
    work = Path(work)
    weights = Path(weights)
    prof = get_profile(load_json(Path(work) / "meta.json", {}).get("profile") or "tritonia_tif")
    dist = dist or prof["match_dist"]
    imgsz = imgsz or prof["imgsz"]
    base_step = prof["track_step"]
    kinds = kinds or list(LEVELS)
    from types import SimpleNamespace
    a = SimpleNamespace(**{k: v for k, v in locals().items() if k != 'SimpleNamespace'})
    data = a.data or Path(load_json(a.work / "meta.json", {}).get("data", ""))
    root = a.work / "degrade" / f"{a.split}_{a.tracker}"
    rows = []

    def one(kind: str, level: float, folder: str) -> dict:
        out = root / folder
        settings = dict(imgsz=a.imgsz, tracker=a.tracker, max_frames=a.max_frames,
                        degrade=None if kind in ("baseline", "frame_step") else kind,
                        level=level, frame_step=base_step * (int(level) if kind == "frame_step" else 1))
        if not run_is_current(out, a.weights, **settings):  # finished levels are skipped on re-run
            if a.deadline and time.time() > a.deadline:
                return None  # out of session time: left for the next run
            run_tracking(a.work, data, a.weights, a.split, out, device=a.device, imgsz=a.imgsz,
                         tracker=a.tracker, degrade_kind=settings["degrade"], degrade_level=level,
                         frame_step=settings["frame_step"], max_frames=a.max_frames, quiet=True)
        m = evaluate(a.work, out, a.dist, quiet=True, track_filter=a.track_filter)
        print(f"{kind:>10} {level:>6}: IDF1 {m['IDF1']:.3f}  MOTA {m['MOTA']:.3f}  recall {m['recall']:.3f}")
        return m

    root.mkdir(parents=True, exist_ok=True)
    base = one("baseline", 0, "baseline")
    left = 0 if base is not None else 1
    for kind in a.kinds:
        for level in LEVELS[kind]:
            m = base if level == BASELINE[kind] else one(kind, level, f"{kind}_{level}")
            if m is None:
                left += 1
                continue
            rows.append({"kind": kind, "level": level, **{k: m[k] for k in METRICS}})
    save_json(root / "status.json", {"levels_done": len(rows), "levels_left": left, "complete": left == 0})
    if left:
        print(f"\nSession time is up: {left} level(s) not run yet. Run again (with this output attached on "
              "Kaggle) and only the missing levels are tracked.")
    if not rows:
        return rows

    with open(root / "curves.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "level", *METRICS])
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, kind in zip(axes.flat, LEVELS):
        pts = [r for r in rows if r["kind"] == kind]
        if not pts:
            ax.axis("off")
            continue
        x = range(len(pts))
        for metric, style in (("IDF1", "-o"), ("MOTA", "--s"), ("recall", ":^")):
            ax.plot(x, [p[metric] for p in pts], style, label=metric)
        ax.set_xticks(list(x), [str(p["level"]) for p in pts])
        ax.set_title(kind)
        ax.set_ylim(min(0, min(p["MOTA"] for p in pts)), 1)
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle(f"Tracking vs image degradation ({a.split}, {a.tracker} tracker, match radius {a.dist:g}px)")
    fig.savefig(root / "curves.png", dpi=130)
    print(f"Wrote {root / 'curves.csv'} and {root / 'curves.png'}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--kinds", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--dist", type=float, help="match radius px (default: the profile's)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, help="default: the profile's")
    ap.add_argument("--max-frames", type=int, help="only the first N frames per day (faster)")
    ap.add_argument("--tracker", default="bytetrack", choices=TRACKER_CHOICES)
    ap.add_argument("--hours", type=float, help="stop starting new levels after this many hours")
    a = ap.parse_args()
    import time
    hours = vars(a).pop("hours")
    run_degrade(**vars(a), deadline=time.time() + hours * 3600 if hours else None)


if __name__ == "__main__":
    main()
