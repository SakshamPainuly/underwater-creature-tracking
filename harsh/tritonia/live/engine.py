"""Live tracking engine: reads a video, detects slugs with the trained YOLO model, tracks them with the
same DistanceTracker and settings as the scored runs, and draws the overlay.

One frame of the Hermissenda videos is one second of real time. The scored runs track every 5th frame
(conf 0.1, imgsz 960, memory 900 frames); those are the defaults here.
"""
from __future__ import annotations

import csv
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import get_profile  # noqa: E402
from track import DistanceTracker  # noqa: E402

PROFILE = get_profile("hermissenda_mp4")
MEMORY_FRAMES = PROFILE["track_buffer_frames"]          # 900 s: how long a lost slug is remembered
GATE_CAP = max(150.0, 4.0 * PROFILE["box"])
MATCH_PX = PROFILE["match_dist"]                         # 30 px: a detection this close to a click finds it
STREAM_WIDTH = 1280
TRAIL_STEPS = 40
HISTORY = 600
VISIBLE_AFTER_HITS = 2


@dataclass(frozen=True)
class Settings:
    """What the viewer can change. Frozen: every change makes a new Settings."""
    video: str = ""
    playing: bool = False
    frame_step: int = PROFILE["track_step"]
    conf: float = 0.10
    imgsz: int = PROFILE["imgsz"]
    max_fps: float = 12.0
    show_boxes: bool = True
    show_ids: bool = True
    show_trails: bool = True
    show_raw: bool = False
    show_labels: bool = True


@dataclass
class Stats:
    frame: int = 0
    n_frames: int = 0
    infer_ms: float = 0.0
    fps: float = 0.0
    on_screen: int = 0
    raw_dets: int = 0
    tracks_total: int = 0
    labelled_now: int = 0
    found_now: int = 0
    labelled_total: int = 0
    found_total: int = 0
    history: list = field(default_factory=list)
    error: str = ""


def hue_bgr(track_id: int) -> tuple[int, int, int]:
    """A stable, distinct colour per track id."""
    hsv = np.uint8([[[int(track_id * 137.508) % 180, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def load_labels(path: Path | None) -> dict[int, list[tuple[float, float]]]:
    """Clicked slug positions for a clip: CSV clip_frame,x,y (frame = 0-based index in the clip)."""
    labels: dict[int, list] = defaultdict(list)
    if path is None or not path.exists():
        return labels
    with open(path) as fh:
        for r in csv.DictReader(fh):
            labels[int(r["clip_frame"])].append((float(r["x"]), float(r["y"])))
    return labels


def match_labels(points, centres, dist=MATCH_PX) -> list[bool]:
    """For each labelled point, whether a detection centre lies within `dist` (one-to-one, Hungarian)."""
    if not points or not len(centres):
        return [False] * len(points)
    from scipy.optimize import linear_sum_assignment
    d = np.linalg.norm(np.array(points)[:, None] - np.array(centres)[None], axis=2)
    rows, cols = linear_sum_assignment(np.where(d <= dist, d, 1e9))
    hit = [False] * len(points)
    for r, c in zip(rows, cols):
        hit[r] = bool(d[r, c] <= dist)
    return hit


class Engine:
    """Runs in a background thread. `latest_jpeg` and `stats` are read by the web server."""

    def __init__(self, weights: Path, videos_dir: Path, device: str | None = None, detector=None):
        self.weights, self.videos_dir = Path(weights), Path(videos_dir)
        self.device = device or self._pick_device()
        self.detector = detector  # injectable for tests: callable(img, conf, imgsz) -> array[n, 5]
        self.settings = Settings()
        self.stats = Stats()
        self.latest_jpeg: bytes = b""
        self.frame_no = 0
        self.tracker_step = 0
        self._lock = threading.Lock()
        self._cap = None
        self._open_video = ""
        self._seek_to: int | None = None
        self._redraw = False
        self._step_request = False
        self._stop = threading.Event()
        self._last = None  # (frame, rows, raw dets, labels) of the frame on screen

    @staticmethod
    def _pick_device() -> str:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            return "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------ control (called from the server)
    def videos(self) -> list[str]:
        return sorted(p.name for p in self.videos_dir.glob("*.mp4"))

    def update(self, **changes) -> Settings:
        allowed = {k: v for k, v in changes.items() if k in Settings.__dataclass_fields__}
        with self._lock:
            old = self.settings
            self.settings = replace(old, **allowed)
            if self.settings.video != old.video:
                self._seek_to = 0
            else:
                self._redraw = True  # other settings apply from the next frame, tracks kept
            return self.settings

    def seek(self, frame: int) -> None:
        with self._lock:
            self._seek_to = max(0, int(frame))

    def step_once(self) -> None:
        with self._lock:
            self._step_request = True

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ detection
    def _load_model(self):
        if self.detector is not None:
            return
        from ultralytics import YOLO
        model = YOLO(str(self.weights))

        def detect(img, conf, imgsz):
            b = model.predict(img, conf=conf, imgsz=imgsz, device=self.device, verbose=False)[0].boxes
            return np.column_stack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()]) if len(b) else np.zeros((0, 5))
        self.detector = detect

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        try:
            self._load_model()
        except Exception as exc:  # noqa: BLE001 - shown in the UI
            self.stats.error = f"Could not load the model: {exc}"
            return
        vids = self.videos()
        if vids and not self.settings.video:
            self.update(video=vids[0])
        while not self._stop.is_set():
            with self._lock:
                s, seek, redraw, step_req = self.settings, self._seek_to, self._redraw, self._step_request
                self._seek_to, self._redraw, self._step_request = None, False, False
            if not s.video:
                time.sleep(0.2)
                continue
            if s.video != self._open_video or seek is not None:
                self._reset(s, 0 if s.video != self._open_video else seek)
                step_req = True  # show the first frame straight away
            if self._open_video and self.tracker_step != s.frame_step:
                self._retune(s.frame_step)
            if not (s.playing or step_req):
                if redraw and self._last:
                    self._render(s, *self._last)
                time.sleep(0.03)
                continue
            t0 = time.time()
            self._process_next(s)
            wait = 1.0 / max(0.5, s.max_fps) - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)

    def _reset(self, s: Settings, start: int) -> None:
        if self._cap is not None:
            self._cap.release()
        path = self.videos_dir / s.video
        self._cap = cv2.VideoCapture(str(path))
        self._open_video = s.video
        if not self._cap.isOpened():
            self.stats = Stats(error=f"Could not open {s.video}")
            self._next_frame, self.labels = 0, {}
            return
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = min(start, max(0, n - 1))
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self._open_video = s.video
        self._next_frame = start
        self.labels = load_labels(path.with_suffix(".labels.csv"))
        self.tracker = DistanceTracker(s.frame_step, max(1, MEMORY_FRAMES // s.frame_step),
                                       gate_base=PROFILE["gate_base"], gate_per_frame=PROFILE["gate_per_frame"],
                                       gate_cap=GATE_CAP)
        self.tracker_step = s.frame_step
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL_STEPS))
        self.seen_ids: set[int] = set()
        self.history: deque = deque(maxlen=HISTORY)
        self.stats = Stats(frame=start, n_frames=n)
        self._fps_t = deque(maxlen=20)
        self._warm_up(s, start)

    def _warm_up(self, s: Settings, start: int) -> None:
        """Feed the tracker the frame one step before `start`, so slugs on the first frame shown are
        already confirmed (a track needs two sightings before it is drawn)."""
        prev = start - s.frame_step
        if prev < 0:
            return
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, prev)
        ok, img = self._cap.read()
        if ok:
            self.tracker.update(self.detector(img, s.conf, s.imgsz), prev)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    def _retune(self, frame_step: int) -> None:
        """Keep the live tracks but switch gate and memory to a new frame step (as the scored runs set them)."""
        self.tracker.gate = min(GATE_CAP, PROFILE["gate_base"] + PROFILE["gate_per_frame"] * frame_step)
        self.tracker.buffer = max(1, MEMORY_FRAMES // frame_step)
        self.tracker_step = frame_step

    def _read(self, s: Settings):
        """Next frame to track, skipping frame_step - 1 frames (grab is cheap, no decode)."""
        f = self._next_frame
        if f >= self.stats.n_frames:
            self.update(playing=False)
            return None, f
        if self._cap.get(cv2.CAP_PROP_POS_FRAMES) != f:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = self._cap.read()
        for _ in range(s.frame_step - 1):
            self._cap.grab()
        self._next_frame = f + s.frame_step
        return (img if ok else None), f

    def _process_next(self, s: Settings) -> None:
        img, f = self._read(s)
        if img is None:
            return
        t0 = time.time()
        dets = self.detector(img, s.conf, s.imgsz)
        infer_ms = (time.time() - t0) * 1000
        rows = self.tracker.update(dets, f)
        now = [r for r in rows if r[0] == f]
        for _, tid, x1, y1, x2, y2, _ in now:
            self.trails[int(tid)].append((int(f), float(x1 + x2) / 2, float(y1 + y2) / 2))
            self.seen_ids.add(int(tid))
        labels = self.labels.get(f, [])
        hits = match_labels(labels, [((r[2] + r[4]) / 2, (r[3] + r[5]) / 2) for r in now])
        self._fps_t.append(time.time())
        st = self.stats
        st.frame, st.infer_ms, st.on_screen, st.raw_dets = int(f), float(infer_ms), len(now), len(dets)
        st.tracks_total = len(self.seen_ids)
        found = int(sum(hits))
        st.labelled_now, st.found_now = len(labels), found
        st.labelled_total += len(labels)
        st.found_total += found
        st.fps = (len(self._fps_t) - 1) / (self._fps_t[-1] - self._fps_t[0]) if len(self._fps_t) > 1 else 0.0
        self.history.append((int(f), len(now)))
        st.history = list(self.history)
        self._last = (img, f, now, dets, labels, hits)
        self._render(s, *self._last)

    # ------------------------------------------------------------------ drawing
    def _render(self, s: Settings, img, f, now, dets, labels, hits) -> None:
        out = img.copy()
        th = max(2, img.shape[1] // 640)
        if s.show_raw:
            for x1, y1, x2, y2, c in dets:
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (160, 160, 160), 1)
                cv2.putText(out, f"{c:.2f}", (int(x1), int(y2) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if s.show_trails:
            for tid, pts in self.trails.items():
                recent = [p for p in pts if f - p[0] <= TRAIL_STEPS * s.frame_step]
                if len(recent) > 1:
                    poly = np.array([[int(x), int(y)] for _, x, y in recent], np.int32)
                    cv2.polylines(out, [poly], False, hue_bgr(tid), th, cv2.LINE_AA)
        if s.show_labels:
            for (x, y), hit in zip(labels, hits):
                colour = (240, 245, 235) if hit else (80, 90, 255)
                cv2.circle(out, (int(x), int(y)), int(MATCH_PX), colour, th, cv2.LINE_AA)
        for _, tid, x1, y1, x2, y2, c in now:
            colour = hue_bgr(tid)
            if s.show_boxes:
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), colour, th, cv2.LINE_AA)
            if s.show_ids:
                label = f"#{tid}"
                (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(out, (int(x1), int(y1) - tht - 10), (int(x1) + tw + 8, int(y1)), colour, -1)
                cv2.putText(out, label, (int(x1) + 4, int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2,
                            cv2.LINE_AA)
        scale = STREAM_WIDTH / out.shape[1]
        if scale < 1:
            out = cv2.resize(out, (STREAM_WIDTH, int(out.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            self.latest_jpeg = buf.tobytes()
            self.frame_no += 1

    def snapshot(self, out_dir: Path) -> Path | None:
        """Save the frame on screen (with overlay) as a JPEG; returns its path."""
        if not self.latest_jpeg:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{Path(self.settings.video).stem}_frame{self.stats.frame}.jpg"
        p.write_bytes(self.latest_jpeg)
        return p
