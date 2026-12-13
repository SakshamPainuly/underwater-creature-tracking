"""Step 4: run detector + tracker over whole days (every frame of every camera in the split).

    python tritonia/track.py --work D:/tritonia_work --weights .../best.pt --split val --tracker distance

Reads frames straight from the TIFs (no PNGs needed). Each camera gets its own tracker,
so IDs never jump between cameras. Writes <out>/<day>.csv with one row per tracked slug
per frame, and <out>/run.json describing the run (used to detect stale results).

Trackers:
  bytetrack  ultralytics ByteTrack: links boxes by overlap (IoU). Breaks once a slug moves
             about one box width between the frames used.
  distance   (v2) links detections to tracks by centre distance (Hungarian), with a gate
             that grows with the frame step. Suits small, slow, look-alike slugs.

Use --split val while tuning. Run --split test once, at the end (locked test set).
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import Stack, crop_cam, degrade, find_days, get_profile, load_json, safe, save_json, units_in_split

TRACKER_CHOICES = ("bytetrack", "botsort", "distance")


def tracker_cfg(work: Path, kind: str, track_buffer: int) -> Path:
    """Copy ultralytics' default tracker config and lengthen the buffer.

    Frames are 15 s apart and slugs sit still for long stretches or get briefly hidden,
    so a lost track is kept alive for track_buffer frames (60 = 15 min) before its ID dies.
    """
    import ultralytics
    import yaml
    src = Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{kind}.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg["track_buffer"] = track_buffer
    dst = work / "trackers" / f"{kind}_buf{track_buffer}.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(yaml.safe_dump(cfg))
    return dst


class DistanceTracker:
    """Nearest-centre tracker for slow, small objects.

    Each processed frame: Hungarian match of detections to live tracks by centre distance,
    allowed up to `gate` px. The gate grows with the time between processed frames
    (profile gate_base + gate_per_frame x frame_step, capped), from measured slug speeds.
    Unmatched detections with conf >= new_conf start tracks; a track dies after missing
    `buffer` processed frames. Tracks are reported once confirmed (2 hits), and the
    detection that started them is reported too.
    """

    def __init__(self, frame_step: int = 1, buffer: int = 60, new_conf: float = 0.25, gate: float | None = None,
                 gate_base: float = 15.0, gate_per_frame: float = 11.0, gate_cap: float = 150.0):
        self.gate = gate or min(gate_cap, gate_base + gate_per_frame * frame_step)
        self.buffer, self.new_conf = buffer, new_conf
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def update(self, dets: np.ndarray, frame: int) -> list[tuple]:
        """dets: array[n, 5] of x1, y1, x2, y2, conf. Returns [(frame, id, x1, y1, x2, y2, conf)]."""
        out, ids = [], list(self.tracks)
        centres = (dets[:, :2] + dets[:, 2:4]) / 2 if len(dets) else np.zeros((0, 2))
        matched_d, matched_t = set(), set()
        if ids and len(dets):
            tc = np.array([self.tracks[i]["c"] for i in ids])
            d = np.linalg.norm(tc[:, None] - centres[None], axis=2)
            cost = np.where(d <= self.gate, d, 1e9)
            for ti, di in zip(*linear_sum_assignment(cost)):
                if cost[ti, di] < 1e9:
                    t = self.tracks[ids[ti]]
                    t.update(c=centres[di], miss=0, hits=t["hits"] + 1)
                    matched_d.add(di)
                    matched_t.add(ids[ti])
                    if t["hits"] == 2 and t.get("first") is not None:
                        f0, *det0 = t.pop("first")
                        out.append((f0, ids[ti], *det0))
                    if t["hits"] >= 2:
                        out.append((frame, ids[ti], *dets[di]))
        for tid in ids:
            if tid not in matched_t:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > self.buffer:
                    del self.tracks[tid]
        for di in range(len(dets)):
            if di not in matched_d and dets[di, 4] >= self.new_conf:
                self.tracks[self.next_id] = {"c": centres[di], "miss": 0, "hits": 1,
                                             "first": (frame, *dets[di])}
                self.next_id += 1
        return out


_SHA_CACHE: dict = {}


def file_sha(path: Path) -> str:
    """Content hash of a weights file (cached per path/size/mtime). Used instead of paths or
    file times, which change when a Kaggle output is attached to the next session."""
    path = Path(path)
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime)
    if key not in _SHA_CACHE:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA_CACHE[key] = h.hexdigest()[:16]
    return _SHA_CACHE[key]


def run_is_current(out: Path, weights: Path, **settings) -> bool:
    """True if <out>/run.json was made with the same weights (by content) and settings."""
    r = load_json(Path(out) / "run.json")
    if not r or not Path(weights).exists() or r.get("weights_sha") != file_sha(weights):
        return False
    return all(r.get(k) == v for k, v in settings.items())


def track_media(media: Path, cams: list[int], weights: Path, out_csv: Path, *, prof: dict, frame_step: int,
                buffer_steps: int, conf: float, imgsz: int, device="0", tracker="distance", cfg=None,
                degrade_kind=None, degrade_level=0.0, max_frames=None, quiet=False, label="") -> tuple[list, list]:
    """Detect + track every `frame_step`-th frame of one TIF stack or video; write out_csv.
    Returns (processed frame numbers, cameras used)."""
    from ultralytics import YOLO

    t0 = time.time()
    gate_cap = max(150.0, 4.0 * prof["box"])
    with Stack(media) as s:
        cams = [c for c in cams if c < s.grid[0] * s.grid[1]]  # videos have one camera
        n = min(s.n_frames, max_frames or s.n_frames)
        frames = list(range(1, n + 1, frame_step))
        models = {c: YOLO(str(weights)) for c in cams}  # one model (and tracker state) per camera
        dtrk = {c: DistanceTracker(frame_step, buffer_steps, gate_base=prof["gate_base"],
                                   gate_per_frame=prof["gate_per_frame"], gate_cap=gate_cap)
                for c in cams} if tracker == "distance" else {}
        with open(out_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["cam", "frame", "track_id", "x1", "y1", "x2", "y2", "conf"])
            for k, f in enumerate(frames):
                montage = s.frame(f)
                for cam, m in models.items():
                    img = degrade(crop_cam(montage, cam, s.grid), degrade_kind, degrade_level)
                    if tracker == "distance":
                        b = m.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=False)[0].boxes
                        dets = np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()]) if len(b) \
                            else np.zeros((0, 5))
                        rows = dtrk[cam].update(dets, f)
                    else:
                        b = m.track(img, persist=True, tracker=str(cfg), conf=conf, imgsz=imgsz,
                                    device=device, verbose=False)[0].boxes
                        if b is None or b.id is None:
                            continue
                        rows = [(f, tid, *xy, c) for xy, tid, c in
                                zip(b.xyxy.tolist(), b.id.int().tolist(), b.conf.tolist())]
                    for fr, tid, x1, y1, x2, y2, c in rows:
                        w.writerow([cam, fr, int(tid), f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                                    f"{c:.3f}"])
                if not quiet and (k + 1) % 200 == 0:
                    print(f"  {label}: {k + 1}/{len(frames)} frames ({(k + 1) / (time.time() - t0):.1f} fps)")
    return frames, cams


def run_tracking(work: Path, data: Path, weights: Path, split: str, out: Path, *, conf=0.1, imgsz=None,
                 device="0", tracker="bytetrack", track_buffer=None, degrade_kind=None, degrade_level=0.0,
                 frame_step=None, max_frames=None, days=None, quiet=False, profile=None) -> Path:
    """Track every `frame_step`-th frame (default: the profile's track_step, e.g. every 5 s of the
    1 frame/s videos). `track_buffer` is how long a lost slug keeps its ID, in video frames
    (default: the profile's, e.g. 15 min); it is converted to processed frames for the trackers."""
    import math

    work, out = Path(work), Path(out)
    prof = get_profile(profile or load_json(work / "meta.json", {}).get("profile") or "tritonia_tif")
    frame_step = frame_step or prof["track_step"]
    imgsz = imgsz or prof["imgsz"]
    track_buffer = track_buffer or prof["track_buffer_frames"]
    buffer_steps = max(2, math.ceil(track_buffer / frame_step))  # in processed frames
    splits = load_json(work / "splits.json")
    if splits is None:
        raise SystemExit("splits.json missing. Run prepare.py first.")
    units = units_in_split(splits, split)
    if days:
        units = {d: c for d, c in units.items() if d in days}
    all_days = {d.day: d for d in find_days(data) if d.tif}
    missing = [d for d in units if d not in all_days]
    if missing:
        raise SystemExit(f"TIF/video files not found for {missing}")
    cfg = tracker_cfg(work, tracker, buffer_steps) if tracker != "distance" else None
    out.mkdir(parents=True, exist_ok=True)
    run = {"weights": str(weights), "weights_sha": file_sha(weights), "split": split, "days": {},
           "frame_step": frame_step, "degrade": degrade_kind, "level": degrade_level, "conf": conf,
           "imgsz": imgsz, "tracker": tracker, "track_buffer": track_buffer, "max_frames": max_frames}
    for di, (day, cams) in enumerate(units.items(), 1):
        t0 = time.time()
        frames, cams = track_media(all_days[day].tif, cams, weights, out / f"{safe(day)}.csv", prof=prof,
                                   frame_step=frame_step, buffer_steps=buffer_steps, conf=conf, imgsz=imgsz,
                                   device=device, tracker=tracker, cfg=cfg, degrade_kind=degrade_kind,
                                   degrade_level=degrade_level, max_frames=max_frames, quiet=quiet, label=day)
        run["days"][day] = {"frames": frames[-1] if frames else 0, "processed": len(frames), "cams": cams}
        if not quiet:
            print(f"[{di}/{len(units)}] {day} cams {cams}: {len(frames)} frames in {time.time() - t0:.0f}s")
    save_json(out / "run.json", run)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--data", type=Path, help="raw data folder (default: the one prepare.py used)")
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--out", type=Path, help="default: <work>/tracks/<split>_<tracker>")
    ap.add_argument("--conf", type=float, default=0.1, help="low on purpose: trackers use weak boxes too")
    ap.add_argument("--imgsz", type=int, help="default: the profile's (must match training)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--tracker", default="bytetrack", choices=TRACKER_CHOICES)
    ap.add_argument("--track-buffer", type=int, help="video frames a lost track survives (default: profile, 15 min)")
    ap.add_argument("--frame-step", type=int, help="use every Nth frame (default: profile, e.g. 5 for 1 frame/s video)")
    ap.add_argument("--max-frames", type=int, help="only the first N frames of each day (quick check)")
    a = ap.parse_args()
    data = a.data or Path(load_json(a.work / "meta.json", {}).get("data", ""))
    out = a.out or a.work / "tracks" / f"{a.split}_{a.tracker}"
    run_tracking(a.work, data, a.weights, a.split, out, conf=a.conf, imgsz=a.imgsz, device=a.device,
                 tracker=a.tracker, track_buffer=a.track_buffer, frame_step=a.frame_step,
                 max_frames=a.max_frames)
    print(f"Tracks in {out}. Next: python tritonia/evaluate.py --work {a.work} --pred {out}")


if __name__ == "__main__":
    main()
