"""Pseudo-labels for self-training: let a trained model ("teacher") label the slugs the annotator missed.

    python tritonia/pseudolabel.py --work D:/work_selftrain --data D:/raw --weights D:/work_v2/runs/slug_yolo11s/weights/best.pt

Why: the 12 Nov audit found many real, clearly visible Hermissenda that were never clicked. In training
they are taught as background, which fits the rising validation loss. Self-training adds the teacher's
most trustworthy tracks on the TRAINING videos as extra labels, then a fresh model is trained on both.

What counts as a pseudo-label (all must hold):
  * a track on a training video, tracked every `frame_step` frames with the teacher
  * passes the slug filter: >= min_len detections, median speed <= max_speed px/frame, mean confidence >= min_conf
    (stricter than the scoring filter: we only want slugs the teacher is sure about)
  * only its detections that are NOT near a labelled point in the same frame are used: a slug that is
    unlabelled for a while and labelled later (the "late start" pattern) contributes exactly its unlabelled
    stretch. Tracks that are almost entirely labelled already (>= `max_overlap`) add nothing and are skipped.
The kept tracks are gap-filled like the real tracks and written to <work>/gt/<video>_pseudo.csv.
Validation and test scoring never read these files: only training images get the extra boxes.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import fill_gaps, find_days, get_profile, load_json, safe, save_json, units_in_split
from evaluate import keep_track, track_stats
from prepare import day_gt
from track import file_sha, run_is_current, run_tracking

PSEUDO_FILTER = {"min_len": 12, "max_speed": 1.5, "min_conf": 0.5}


def json_dumps_sorted(obj) -> bytes:
    import json
    return json.dumps(obj, sort_keys=True, default=str).encode()
PSEUDO_ID_OFFSET = 1_000_000


def select_pseudo(pred_csv: Path, gt_rows: list[dict], prof: dict, flt: dict, exclude_dist: float,
                  max_overlap: float = 0.95) -> tuple[list[dict], dict]:
    """Turn one video's teacher tracks into pseudo ground-truth rows (see module docstring)."""
    gt = defaultdict(list)
    for r in gt_rows:
        gt[(r["cam"], r["frame"])].append((r["x"], r["y"]))
    tracks = defaultdict(list)
    with open(pred_csv) as fh:
        for r in csv.DictReader(fh):
            cx = (float(r["x1"]) + float(r["x2"])) / 2
            cy = (float(r["y1"]) + float(r["y2"])) / 2
            tracks[(int(r["cam"]), int(r["track_id"]))].append((int(r["frame"]), cx, cy, float(r["conf"])))

    def near_gt(cam, f, x, y):
        return any((x - gx) ** 2 + (y - gy) ** 2 <= exclude_dist ** 2 for gx, gy in gt.get((cam, f), ()))

    rows, stats = [], {"teacher_tracks": len(tracks), "kept_tracks": 0, "dropped_filter": 0, "dropped_labelled": 0}
    for (cam, tid), dets in tracks.items():
        dets.sort()
        if not keep_track(track_stats(dets), flt):
            stats["dropped_filter"] += 1
            continue
        overlap = np.mean([near_gt(cam, f, x, y) for f, x, y, _ in dets])
        if overlap >= max_overlap:
            stats["dropped_labelled"] += 1
            continue
        arr = np.array([(f, x, y) for f, x, y, _ in dets], dtype=float)
        added = 0
        for piece in fill_gaps(arr, prof["max_gap"], prof["rest_px"]):
            for f, x, y, _ in piece:
                f = int(f)
                if not near_gt(cam, f, x, y):  # never put a second box on a labelled slug
                    rows.append({"cam": cam, "frame": f, "gt_id": PSEUDO_ID_OFFSET + tid, "x": float(x),
                                 "y": float(y), "clicked": 0, "track": -tid})
                    added += 1
        stats["kept_tracks"] += added > 0
    stats["pseudo_points"] = len(rows)
    return rows, stats


def run_pseudolabel(work, data, weights, *, profile=None, split="train", tracker="distance", frame_step=10,
                    flt=None, exclude_dist=None, device="0", imgsz=None, deadline=None, quiet=False) -> dict:
    """Track every video of `split` with the teacher (resumable per video), then write pseudo-labels.

    Returns a summary; <work>/pseudo_report.json has the per-video counts. If `deadline` (time.time())
    passes, videos not yet tracked are left for the next run and `complete` is False.
    """
    import time
    work, weights = Path(work), Path(weights)
    prof = get_profile(profile or load_json(work / "meta.json", {}).get("profile") or "hermissenda_mp4")
    flt = flt or PSEUDO_FILTER
    exclude_dist = exclude_dist or 2 * prof["match_dist"]
    imgsz = imgsz or prof["imgsz"]
    splits = load_json(work / "splits.json")
    if splits is None:
        raise SystemExit("splits.json missing: copy the teacher run's split first")
    media = {d.day: d for d in find_days(data) if d.media and d.mdf}
    days = [d for d in units_in_split(splits, split) if d in media]
    report, left = {}, 0
    for i, day in enumerate(days, 1):
        out = work / "tracks" / f"pseudo_{tracker}" / safe(day)
        if not run_is_current(out, weights, imgsz=imgsz, tracker=tracker, frame_step=frame_step, degrade=None,
                              max_frames=None):
            if deadline and time.time() > deadline:
                left += 1
                continue
            run_tracking(work, data, weights, split, out, imgsz=imgsz, device=device, tracker=tracker,
                         frame_step=frame_step, days=[day], quiet=True, profile=prof)
        gt_rows = day_gt(media[day].media, media[day].mdf, prof, "v2")[0]
        rows, st = select_pseudo(out / f"{safe(day)}.csv", gt_rows, prof, flt, exclude_dist)
        path = work / "gt" / f"{safe(day)}_pseudo.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["cam", "frame", "gt_id", "x", "y", "clicked", "track"])
            w.writeheader()
            w.writerows(rows)
        report[day] = st
        if not quiet:
            print(f"[{i}/{len(days)}] {day}: kept {st['kept_tracks']} of {st['teacher_tracks']} teacher tracks "
                  f"({st['dropped_labelled']} were labelled slugs) -> {st['pseudo_points']} pseudo points")
    summary = {"teacher": str(weights), "filter": flt, "exclude_dist": exclude_dist, "frame_step": frame_step,
               "videos_done": len(report), "videos_left": left, "complete": left == 0,
               "kept_tracks": sum(r["kept_tracks"] for r in report.values()),
               "pseudo_points": sum(r["pseudo_points"] for r in report.values()),
               "per_video": report}
    import hashlib
    summary["fingerprint"] = hashlib.sha256(json_dumps_sorted(
        {"filter": flt, "teacher_sha": file_sha(weights), "per_video": report})).hexdigest()[:16]
    save_json(work / "pseudo_report.json", summary)
    if not quiet:
        print(f"\nPseudo-labels: {summary['kept_tracks']} tracks, {summary['pseudo_points']} points on "
              f"{len(report)} videos" + ("" if summary["complete"] else f" ({left} videos left for the next run)"))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path, help="the self-training work folder (needs splits.json)")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path, help="teacher weights (best.pt of the v2 run)")
    ap.add_argument("--tracker", default="distance")
    ap.add_argument("--frame-step", type=int, default=10)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    run_pseudolabel(a.work, a.data, a.weights, tracker=a.tracker, frame_step=a.frame_step, device=a.device)


if __name__ == "__main__":
    main()
