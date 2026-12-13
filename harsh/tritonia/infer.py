"""Run the chosen model on the videos nobody labelled (no .mdf) and summarise the slug tracks per video.

    python tritonia/infer.py --data D:/raw --weights .../best.pt --out D:/infer

Same detector settings and distance tracker as the scored runs (track.py), so the numbers in RESULTS.md describe
these tracks too. Writes, in --out:

  tracks/<video>.csv    every track point (cam, frame, track_id, x1, y1, x2, y2, conf), as track.py writes them
  tracks/run.json       weights hash and settings; videos already done with the same weights are skipped
  summary.csv           one row per video: hours, tracks, tracks lasting >= 1 / 10 min, slugs visible at once
  timeline.csv          slugs visible (mean over each 10-minute bin) per video
  previews/<video>.jpg  one frame per video with the >= 1 min tracks boxed, to eyeball the result

A "track" is not a slug: one slug often gets several track ids (ID recall on val is about 0.6), sometimes two at once.
"Slugs visible" counts the distinct places with a track on a frame (tracks within the 30 px match distance count once),
so it does not depend on ids; it is the better estimate of how many slugs are there.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import Stack, find_days, get_profile, load_json, safe, save_json
from track import file_sha, track_media

MIN_TRACK_S = 60          # a track must span this long to count as a slug (drops one-frame flickers)
LONG_TRACK_S = 600        # "long" tracks: 10 min
BIN_S = 600               # timeline bin: 10 min
CONF = 0.1                # same detector threshold as the scored runs


def unlabelled_videos(data: Path, only: list[str] | None = None) -> list:
    """Videos with no .mdf next to them (or exactly `only`, by name)."""
    days = [d for d in find_days(data) if d.media]
    if only:
        days = [d for d in days if d.day in set(only)]
        missing = sorted(set(only) - {d.day for d in days})
        if missing:
            raise SystemExit(f"videos not found: {missing}")
        return days
    return [d for d in days if d.mdf is None]


def read_tracks(path: Path) -> dict[int, list[tuple]]:
    """track_id -> sorted [(frame, cx, cy, conf, x1, y1, x2, y2)] (one camera per video)."""
    tracks = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            tracks[int(r["track_id"])].append((int(r["frame"]), (x1 + x2) / 2, (y1 + y2) / 2, float(r["conf"]),
                                               x1, y1, x2, y2))
    return {k: sorted(v) for k, v in tracks.items()}


def count_distinct(points: list[tuple[float, float]], dist: float) -> int:
    """Number of objects among track centres on one frame: centres closer than `dist` (two tracks on one slug)
    count once. Greedy: each point joins the first earlier group within `dist`."""
    groups: list[tuple[float, float]] = []
    for x, y in points:
        if not any((x - gx) ** 2 + (y - gy) ** 2 <= dist ** 2 for gx, gy in groups):
            groups.append((x, y))
    return len(groups)


def summarise_video(tracks: dict[int, list], n_frames: int, frame_step: int, spf: float,
                    dedup_px: float = 30.0) -> tuple[dict, list]:
    """Per-video counts and the 10-minute timeline of slugs visible at once (overlapping tracks counted once)."""
    span = {t: (d[-1][0] - d[0][0]) * spf for t, d in tracks.items()}
    kept = {t: d for t, d in tracks.items() if span[t] >= MIN_TRACK_S}
    per_frame = defaultdict(list)
    for d in kept.values():
        for p in d:
            per_frame[p[0]].append((p[1], p[2]))
    frames = range(1, n_frames + 1, frame_step)
    visible = np.array([count_distinct(per_frame.get(f, []), dedup_px) for f in frames], float)
    speeds = [np.hypot(b[1] - a[1], b[2] - a[2]) / ((b[0] - a[0]) * spf)
              for d in kept.values() for a, b in zip(d, d[1:]) if b[0] > a[0]]
    row = {"hours": round(n_frames * spf / 3600, 2), "processed_frames": len(visible),
           "tracks_all": len(tracks), "tracks_1min": len(kept),
           "tracks_10min": sum(span[t] >= LONG_TRACK_S for t in kept),
           "slugs_visible_mean": round(float(visible.mean()), 2) if len(visible) else 0.0,
           "slugs_visible_max": int(visible.max()) if len(visible) else 0,
           "frames_with_slug": round(float((visible > 0).mean()), 3) if len(visible) else 0.0,
           "median_track_min": round(float(np.median([span[t] for t in kept])) / 60, 1) if kept else 0.0,
           "median_speed_px_per_min": round(float(np.median(speeds)) * 60, 1) if speeds else 0.0}
    per_bin = max(1, round(BIN_S / (frame_step * spf)))
    timeline = [{"minute": int(i * frame_step * spf / 60), "slugs_visible": round(float(visible[i:i + per_bin].mean()), 2)}
                for i in range(0, len(visible), per_bin)]
    return row, timeline


def preview(media: Path, tracks: dict[int, list], out: Path, frame_step: int, spf: float) -> None:
    """The processed frame with the most >= 1 min tracks, boxes drawn, as a 960 px wide JPG."""
    import cv2
    kept = {t: d for t, d in tracks.items() if (d[-1][0] - d[0][0]) * spf >= MIN_TRACK_S}
    by_frame = defaultdict(list)
    for t, d in kept.items():
        for p in d:
            by_frame[p[0]].append((t, p))
    if not by_frame:
        return
    f = max(by_frame, key=lambda k: (len(by_frame[k]), -k))
    with Stack(media) as s:
        img = s.frame(f)
    img = np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img.copy()
    for t, p in by_frame[f]:
        x1, y1, x2, y2 = (int(v) for v in p[4:8])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 3)
        cv2.putText(img, str(t), (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(img, f"frame {f}: {len(by_frame[f])} tracks", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (0, 255, 255), 3)
    w = 960
    img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_inference(data, weights, out, *, videos=None, profile="hermissenda_mp4", frame_step=None, device="0",
                  max_frames=None, max_hours=None, previews=True, quiet=False) -> dict:
    """Track every unlabelled video (resumable), then write summary.csv, timeline.csv and previews."""
    data, weights, out = Path(data), Path(weights), Path(out)
    prof = get_profile(profile)
    spf = prof["seconds_per_frame"]
    frame_step = frame_step or prof["track_step"]
    buffer_steps = max(2, math.ceil(prof["track_buffer_frames"] / frame_step))
    tdir = out / "tracks"
    tdir.mkdir(parents=True, exist_ok=True)
    sha = file_sha(weights)
    settings = {"weights_sha": sha, "frame_step": frame_step, "conf": CONF, "imgsz": prof["imgsz"],
                "tracker": "distance", "track_buffer": prof["track_buffer_frames"], "max_frames": max_frames}
    run = load_json(tdir / "run.json", {}) or {}
    if any(run.get(k) != v for k, v in settings.items()):
        run = {**settings, "weights": str(weights), "days": {}}  # other weights or settings: start over
    vids = unlabelled_videos(data, videos)
    if not quiet:
        print(f"{len(vids)} videos to track ({sum(d.day in run['days'] for d in vids)} already done)")
    t_start = time.time()
    for i, d in enumerate(vids, 1):
        csv_path = tdir / f"{safe(d.day)}.csv"
        if d.day in run["days"] and csv_path.exists():
            continue
        if max_hours and (time.time() - t_start) / 3600 > max_hours:
            print(f"Stopping before {d.day}: {max_hours} h used. Run again (with this output attached) to continue.")
            break
        t0 = time.time()
        tmp = csv_path.with_suffix(".part")
        frames, _ = track_media(d.media, [0], weights, tmp, prof=prof, frame_step=frame_step,
                                buffer_steps=buffer_steps, conf=CONF, imgsz=prof["imgsz"], device=device,
                                max_frames=max_frames, quiet=quiet, label=d.day)
        tmp.replace(csv_path)
        run["days"][d.day] = {"frames": frames[-1] if frames else 0, "processed": len(frames), "cams": [0],
                              "seconds": round(time.time() - t0)}
        save_json(tdir / "run.json", run)  # after every video, so a cut-off session keeps what it finished
        if not quiet:
            print(f"[{i}/{len(vids)}] {d.day}: {len(frames)} frames in {(time.time() - t0) / 60:.1f} min")
    rows, timeline = [], []
    for d in vids:
        info = run["days"].get(d.day)
        if not info:
            continue
        tracks = read_tracks(tdir / f"{safe(d.day)}.csv")
        row, tl = summarise_video(tracks, info["frames"], frame_step, spf, prof["match_dist"])
        rows.append({"video": d.day, **row})
        timeline += [{"video": d.day, **r} for r in tl]
        if previews:
            preview(d.media, tracks, out / "previews" / f"{safe(d.day)}.jpg", frame_step, spf)
    write_rows(out / "summary.csv", rows)
    write_rows(out / "timeline.csv", timeline)
    result = {"videos": len(vids), "done": len(rows), "summary": rows}
    save_json(out / "summary.json", result)
    if not quiet:
        for r in rows:
            print(f"  {r['video']:<26} {r['hours']:>5} h  tracks>=1min {r['tracks_1min']:>4}  "
                  f"visible mean {r['slugs_visible_mean']:>5} max {r['slugs_visible_max']:>3}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--videos", nargs="+", help="these videos (by name) instead of every unlabelled one")
    ap.add_argument("--device", default="0")
    ap.add_argument("--max-frames", type=int, help="only the first N frames of each video (quick check)")
    ap.add_argument("--max-hours", type=float, help="stop starting new videos after this long")
    args = ap.parse_args()
    run_inference(args.data, args.weights, args.out, videos=args.videos, device=args.device,
                  max_frames=args.max_frames, max_hours=args.max_hours)


if __name__ == "__main__":
    main()
