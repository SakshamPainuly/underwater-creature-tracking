"""Shared helpers for the Tritonia sea-slug pipeline (v2).

Data model (from the professor's files):
  * one TIF stack per day: a 3 x 2 montage of six cameras, one frame every 15 s
  * one MTrackJ .mdf per day: click points (x, y, frame) in montage pixels, frame 1-based
Everything downstream works per camera, in camera-local pixels, with 1-based frame numbers
(the same numbering MTrackJ uses).

v2 changes (from the review of v1):
  * misplaced clicks are dropped / tracks cut at impossible jumps (clean_track)
  * "unlabelled zones": where a track starts late or ends early in mid-picture, the slug was
    probably there but unclicked; training masks that spot and scoring ignores it
  * camera-level split fallback when fewer than 3 labelled days exist
  * stable 16-bit normalisation per stack, memmap released on close, duplicate names reported
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRID_COLS, GRID_ROWS = 3, 2  # TIF montages: 6 cameras laid out 3 across, 2 down
N_CAMS = GRID_COLS * GRID_ROWS  # most cameras any source has (videos have 1)
TIF_EXTS = {".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
MEDIA_EXTS = TIF_EXTS | VIDEO_EXTS
SCHEMA = 3  # bump when prepared data must be rebuilt

# Every threshold that depends on frame rate, resolution or animal size lives here.
# tritonia_tif: 2013 Tritonia montages, 6 cameras of 352x240, one frame per 15 s
#   (values measured from 20130521all_15spf.tif.mdf).
# hermissenda_mp4: 2024 Hermissenda GoPro videos, one camera, 1920x1080, one frame per second
#   (measured 11 Nov 2026 from all 64 tracked videos: clicks every 20 frames; speed p99
#   2.14 px/frame, p99.9 3.44, max 8.6; gap displacement p99 98 px; slugs ~40-80 px).
PROFILES = {
    "tritonia_tif": dict(
        grid=(3, 2), seconds_per_frame=15, box=20, stride=4, max_gap=240, rest_px=15.0,
        jump_px=30.0, speed_px=11.0, edge_px=30.0, zone_margin=5, imgsz=640, match_dist=10.0,
        track_step=1, track_buffer_frames=60, gate_base=15.0, gate_per_frame=11.0, crop_ext=".png"),
    "hermissenda_mp4": dict(
        grid=(1, 1), seconds_per_frame=1, box=60, stride=60, max_gap=600, rest_px=30.0,
        jump_px=40.0, speed_px=4.0, edge_px=60.0, zone_margin=40, imgsz=960, match_dist=30.0,
        track_step=5, track_buffer_frames=900, gate_base=20.0, gate_per_frame=4.0, crop_ext=".jpg"),
}


def detect_profile(days: list) -> str:
    """tritonia_tif for TIF stacks, hermissenda_mp4 for videos; refuses a mix."""
    kinds = {"video" if d.media.suffix.lower() in VIDEO_EXTS else "tif" for d in days if d.media}
    if len(kinds) > 1:
        raise SystemExit("The data mixes TIF stacks and videos: attach one kind at a time.")
    return "hermissenda_mp4" if kinds == {"video"} else "tritonia_tif"


def get_profile(name_or_dict) -> dict:
    p = PROFILES[name_or_dict] if isinstance(name_or_dict, str) else dict(name_or_dict)
    p = dict(p)
    p["grid"] = list(p["grid"])  # list, so it compares equal after a JSON round trip
    return p


def resolve_profile(days: list, profile="auto", **overrides) -> dict:
    """The profile for this data ("auto" = by file type), with any non-None overrides applied."""
    name = detect_profile(days) if profile in (None, "auto") else profile
    prof = get_profile(name) if isinstance(name, str) else get_profile(name)
    prof["name"] = name if isinstance(name, str) else prof.get("name", "custom")
    prof.update({k: v for k, v in overrides.items() if v is not None})
    return prof


# --------------------------------------------------------------------------- files

@dataclass(frozen=True)
class Day:
    day: str              # media stem, e.g. 20130521all_15spf or DEP_20240619_OHT_01_C2
    media: Path | None    # the TIF stack or video
    mdf: Path | None

    @property
    def tif(self) -> Path | None:  # older name, kept so existing code reads naturally
        return self.media


def _key(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".mdf"):
        name = name[:-4]
    for ext in sorted(MEDIA_EXTS, key=len, reverse=True):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name


def is_pipeline_output(p: Path) -> bool:
    """True for files inside a previous run's work folder (e.g. an attached Kaggle output)."""
    return any(part.startswith("tritonia_work") or part == "_test" for part in p.parts)


def find_days(data_root: Path, duplicates: list | None = None) -> list[Day]:
    """Pair every TIF/video with its .mdf by name (X.tif <-> X.tif.mdf, X.mp4 <-> X.mp4.mdf).

    Files whose name already appeared in another folder are skipped and reported
    (printed, and appended to `duplicates` if given). Files inside earlier pipeline
    output folders (tritonia_work*, _test) are ignored.
    """
    tifs: dict[str, Path] = {}
    mdfs: dict[str, Path] = {}
    dups = []
    for p in sorted(Path(data_root).rglob("*")):
        if not p.is_file() or p.name.startswith("._") or is_pipeline_output(p.relative_to(data_root)):
            continue
        suf = p.suffix.lower()
        table = tifs if suf in MEDIA_EXTS else mdfs if suf == ".mdf" else None
        if table is None:
            continue
        k = _key(p)
        if k in table:
            dups.append(f"{p} (kept {table[k]})")
        else:
            table[k] = p
    if dups:
        print(f"WARNING: {len(dups)} duplicate file name(s) skipped, e.g. {dups[0]}")
    if duplicates is not None:
        duplicates.extend(dups)
    keys = sorted(set(tifs) | set(mdfs))
    return [Day(k, tifs.get(k), mdfs.get(k)) for k in keys]


def safe(day: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", day)


def find_data_root(search_root: Path) -> Path:
    """The folder under `search_root` (e.g. /kaggle/input) that holds the .mdf track files.

    Ignores earlier pipeline outputs. If the data is split over several attached datasets
    (e.g. tritonia-slugs-part01, -part02 ...), returns `search_root` itself: find_days scans it
    recursively and still skips pipeline outputs, so all parts are used together.
    """
    roots = set()
    for p in Path(search_root).rglob("*.mdf"):
        rel = p.relative_to(search_root)
        if not is_pipeline_output(rel):
            roots.add(Path(search_root) / rel.parts[0] if len(rel.parts) > 1 else Path(search_root))
    if not roots:
        raise SystemExit(f"No .mdf track files under {search_root}. Attach the Tritonia dataset "
                         "(Add Input -> your dataset) or set DATA_DIR.")
    if len(roots) > 1:
        print(f"Data spread over {len(roots)} attached datasets: using all of them "
              f"({', '.join(sorted(r.name for r in roots))}).")
        return Path(search_root)
    return roots.pop()


def dataset_signature(settings: dict, splits: dict, days: list[str]) -> str:
    """Fingerprint of what the training crops are made from (settings + split + days).

    Used instead of file times to decide whether a trained model is stale, because on
    Kaggle the crops are rebuilt in /tmp every session.
    """
    import hashlib
    blob = json.dumps({"settings": settings, "splits": splits, "days": sorted(days)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_json(path: Path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------- MTrackJ

def parse_mdf(path: Path) -> dict[int, np.ndarray]:
    """Return {track_id: array[n, 3] of (frame, x, y)} sorted by frame.

    Track numbers in MTrackJ restart inside each cluster/assembly, so tracks get a
    fresh sequential id here (1, 2, 3 ... in file order).
    """
    lines = Path(path).read_text(errors="replace").splitlines()
    if not lines or not lines[0].startswith("MTrackJ"):
        raise ValueError(f"{path}: not an MTrackJ data file")
    tracks: dict[int, list] = {}
    cur = None
    for line in lines:
        p = line.split()
        if not p:
            continue
        if p[0] == "Track":
            cur = len(tracks) + 1
            tracks[cur] = []
        elif p[0] == "Point" and cur is not None:
            # Point <id> <x> <y> <z> <t> <c>
            x, y, t = float(p[2]), float(p[3]), float(p[5])
            tracks[cur].append((int(round(t)), x, y))
    out = {}
    for tid, pts in tracks.items():
        if not pts:
            continue
        a = np.array(pts, dtype=float)
        a = a[np.argsort(a[:, 0], kind="stable")]
        _, last = np.unique(a[::-1, 0], return_index=True)  # keep the last click per frame
        a = a[::-1][last]
        out[tid] = a[np.argsort(a[:, 0])]
    return out


def clean_track(track: np.ndarray, jump_px: float = 30.0, speed_px: float = 11.0):
    """Remove misplaced clicks and cut the track at impossible jumps.

    A move between two clicks is "impossible" if it is longer than
    max(jump_px, speed_px * frames_between). speed_px = 11 px/frame is the 99th percentile
    of real slug speed in the 20130521 file; normal speed is ~3 px/frame.
      * a lone click that jumps away and back (spike) is dropped
      * a first/last click that jumps while its neighbours agree is dropped
      * any jump left over cuts the track into separate pieces (new IDs)
    Returns (pieces, n_dropped).
    """
    pts = [tuple(r) for r in track]

    def bad(a, b) -> bool:
        gap = max(1.0, b[0] - a[0])
        return float(np.hypot(b[1] - a[1], b[2] - a[2])) > max(jump_px, speed_px * gap)

    dropped, changed = 0, True
    while changed and len(pts) >= 3:
        changed = False
        if bad(pts[0], pts[1]) and not bad(pts[1], pts[2]):
            pts.pop(0)
            dropped, changed = dropped + 1, True
            continue
        if bad(pts[-2], pts[-1]) and not bad(pts[-3], pts[-2]):
            pts.pop()
            dropped, changed = dropped + 1, True
            continue
        for i in range(1, len(pts) - 1):
            if bad(pts[i - 1], pts[i]) and bad(pts[i], pts[i + 1]) and not bad(pts[i - 1], pts[i + 1]):
                pts.pop(i)
                dropped, changed = dropped + 1, True
                break
    pieces, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or bad(pts[i - 1], pts[i]):
            pieces.append(np.array(pts[start:i], dtype=float))
            start = i
    return pieces, dropped


def fill_gaps(track: np.ndarray, max_gap: int, rest_px: float = 15.0) -> list[np.ndarray]:
    """Linearly interpolate missing frames inside a track.

    Clicks were skipped while slugs rested, so a gap usually means "slug still here".
    In the 20130521 file every gap over 1 h had the slug move < 12 px across it.
    A gap is cut (not filled) only if it is longer than max_gap frames AND the slug
    moved more than rest_px across it, i.e. we cannot tell where it went in between.
    Returns a list of pieces, each array[n, 4] of (frame, x, y, clicked).
    """
    pieces, start = [], 0
    f = track[:, 0].astype(int)
    for i in range(1, len(f) + 1):
        if i == len(f) or (f[i] - f[i - 1] > max_gap
                           and np.hypot(*(track[i, 1:3] - track[i - 1, 1:3])) > rest_px):
            seg = track[start:i]
            frames = np.arange(int(seg[0, 0]), int(seg[-1, 0]) + 1)
            xs = np.interp(frames, seg[:, 0], seg[:, 1])
            ys = np.interp(frames, seg[:, 0], seg[:, 2])
            clicked = np.isin(frames, seg[:, 0].astype(int)).astype(float)
            pieces.append(np.column_stack([frames, xs, ys, clicked]))
            start = i
    return pieces


def build_gt(tracks: dict[int, np.ndarray], width: int, height: int, n_frames: int | None,
             max_gap: int, rest_px: float = 15.0, jump_px: float = 30.0, grid: tuple = (GRID_COLS, GRID_ROWS),
             speed_px: float = 11.0, clean: bool = True):
    """Clean, gap-fill and cut tracks into per-camera pieces in camera-local pixels.

    Returns (rows, stats). rows: list of dicts with cam, frame, gt_id, x, y, clicked, track.
    A track that crosses into another camera's tile becomes a separate gt_id there:
    cameras are angled differently, so we never track across cameras.
    """
    cols, nrows = grid
    cw, ch = width / cols, height / nrows
    rows, next_id = [], 1
    stats = {"dropped_out_of_image": 0, "dropped_past_last_frame": 0, "cam_crossings": 0,
             "long_gap_cuts": 0, "outlier_clicks_dropped": 0, "jump_cuts": 0}
    for tid, tr in tracks.items():
        inside = (tr[:, 1] >= 0) & (tr[:, 1] < width) & (tr[:, 2] >= 0) & (tr[:, 2] < height)
        stats["dropped_out_of_image"] += int((~inside).sum())
        tr = tr[inside]
        if n_frames is not None:
            ok = tr[:, 0] <= n_frames
            stats["dropped_past_last_frame"] += int((~ok).sum())
            tr = tr[ok]
        if len(tr) == 0:
            continue
        if clean:
            cleaned, dropped = clean_track(tr, jump_px, speed_px)
        else:  # v1 behaviour: keep every click
            cleaned, dropped = [tr], 0
        stats["outlier_clicks_dropped"] += dropped
        stats["jump_cuts"] += len(cleaned) - 1
        for cpiece in cleaned:
            pieces = fill_gaps(cpiece, max_gap, rest_px)
            stats["long_gap_cuts"] += len(pieces) - 1
            for piece in pieces:
                col = np.clip((piece[:, 1] // cw).astype(int), 0, cols - 1)
                row = np.clip((piece[:, 2] // ch).astype(int), 0, nrows - 1)
                cam = row * cols + col
                prev_cam = None
                for (frame, x, y, clicked), c, cc, rr in zip(piece, cam, col, row):
                    if c != prev_cam:
                        if prev_cam is not None:
                            stats["cam_crossings"] += 1
                        gid, prev_cam = next_id, c
                        next_id += 1
                    rows.append({"cam": int(c), "frame": int(frame), "gt_id": gid,
                                 "x": float(x - cc * cw), "y": float(y - rr * ch),
                                 "clicked": int(clicked), "track": tid})
    return rows, stats


def unlabelled_zones(rows: list[dict], n_frames: int, cam_w: float, cam_h: float, radius: float,
                     edge_px: float = 30.0, margin: int = 5) -> list[dict]:
    """Places where a slug was probably present but not clicked.

    Slugs don't appear or vanish in mid-picture. If an annotated track starts after the
    first few frames, or ends before the last few, away from the camera edge, the slug was
    most likely sitting there unlabelled before/after. Each zone is a disc (cam, x, y, r)
    active for frames < `before` or frames > `after`.
    """
    by_track = defaultdict(list)
    for r in rows:
        by_track[r["track"]].append(r)
    zones = []
    for tid, rs in by_track.items():
        rs.sort(key=lambda r: r["frame"])
        for r, kind in ((rs[0], "start"), (rs[-1], "end")):
            edge = min(r["x"], cam_w - r["x"], r["y"], cam_h - r["y"])
            if edge <= edge_px:
                continue  # entered/left through the picture edge: genuinely not there
            if kind == "start" and r["frame"] > 1 + margin:
                zones.append({"cam": r["cam"], "x": r["x"], "y": r["y"], "r": radius, "track": tid,
                              "before": r["frame"], "after": None})
            if kind == "end" and r["frame"] < n_frames - margin:
                zones.append({"cam": r["cam"], "x": r["x"], "y": r["y"], "r": radius, "track": tid,
                              "before": None, "after": r["frame"]})
    return zones


def active_zones(zones: list[dict], cam: int, frame: int) -> list[dict]:
    return [z for z in zones if z["cam"] == cam and (
        (z["before"] is not None and frame < z["before"]) or (z["after"] is not None and frame > z["after"]))]


# --------------------------------------------------------------------------- splits

def make_splits(days: list[str], val: float, test: float, seed: int,
                cam_points: dict[int, int] | None = None) -> dict[str, str]:
    """Day-level split; camera-level fallback when fewer than 3 labelled days.

    Keys are a day ("20130521all_15spf") or a day+camera ("20130521all_15spf#c3").
    The camera fallback holds out the same two cameras on every day (one val, one test),
    so test measures a camera view the model never trained on.
    """
    days = sorted(days)
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for d in days:  # videos recorded on the same date stay together (same animals/setup)
        groups[recording_group(d)].append(d)
    keys = sorted(groups)
    if len(keys) < 3 and len(days) >= 3:
        print(f"Only {len(keys)} recording date(s): splitting by file instead of by date.")
        keys, groups = days, {d: [d] for d in days}
    if len(keys) >= 3:
        rng.shuffle(keys)
        n = len(keys)
        n_test, n_val = max(1, round(n * test)), max(1, round(n * val))
        out = {d: "test" for k in keys[:n_test] for d in groups[k]}
        out.update({d: "val" for k in keys[n_test:n_test + n_val] for d in groups[k]})
        out.update({d: "train" for k in keys[n_test + n_val:] for d in groups[k]})
        return dict(sorted(out.items()))
    labelled = sorted(c for c, n in (cam_points or {}).items() if n > 0)
    if len(labelled) < 3:
        raise SystemExit(f"Only {len(days)} labelled day(s) and {len(labelled)} labelled camera(s): "
                         "need at least 3 days, or 3 cameras with tracks, to make train/val/test.")
    rng.shuffle(labelled)
    test_cam, val_cam = labelled[0], labelled[1]
    print(f"Only {len(days)} labelled day(s): splitting by CAMERA (val = cam {val_cam}, test = cam {test_cam}).")
    return {f"{d}#c{c}": ("test" if c == test_cam else "val" if c == val_cam else "train")
            for d in days for c in range(N_CAMS)}


def recording_group(day: str) -> str:
    """The recording date in a file name (DEP_20240619_OHT_01_C2 -> 20240619), else the name."""
    m = re.search(r"(?<!\d)(20\d{6})(?!\d)", day)
    return m.group(1) if m else day


def split_of(splits: dict, day: str, cam: int) -> str | None:
    s = splits.get(day)
    return s if s is not None else splits.get(f"{day}#c{cam}")


def units_in_split(splits: dict, split: str) -> dict[str, list[int]]:
    """{day: [cams]} that belong to `split`."""
    out = defaultdict(set)
    for k, v in splits.items():
        if v != split:
            continue
        if "#c" in k:
            d, c = k.rsplit("#c", 1)
            out[d].add(int(c))
        else:
            out[k].update(range(N_CAMS))
    return {d: sorted(c) for d, c in sorted(out.items())}


# --------------------------------------------------------------------------- TIF stacks

class TifStack:
    """Random access to frames of a (possibly > 4 GB ImageJ) TIF stack, as BGR uint8 montages."""

    grid = (GRID_COLS, GRID_ROWS)

    def __init__(self, path: Path):
        import tifffile
        self.path = Path(path)
        self.tif = tifffile.TiffFile(self.path)
        s = self.tif.series[0]
        self.dtype = s.dtype
        shape, axes = tuple(s.shape), s.axes
        self.rgb = axes.endswith("S") and shape[-1] in (3, 4)
        spatial = 3 if self.rgb else 2
        self.height, self.width = shape[-spatial], shape[-spatial + 1]
        self.n_frames = int(np.prod(shape[:-spatial])) if len(shape) > spatial else 1
        self._base = self._mm = self._pages = self._all = None
        self._range = None  # fixed (lo, hi) for non-8-bit stacks
        try:  # fast path: uncompressed contiguous data (normal for ImageJ stacks)
            self._base = tifffile.memmap(self.path)
            self._mm = self._base.reshape((self.n_frames,) + shape[-spatial:])
        except Exception:
            self._pages = s.pages if len(s.pages) == self.n_frames else None

    def raw(self, frame: int) -> np.ndarray:
        """frame is 1-based, like MTrackJ."""
        i = frame - 1
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {frame} outside 1..{self.n_frames}")
        if self._mm is not None:
            return np.asarray(self._mm[i])
        if self._pages is not None:
            return self._pages[i].asarray()
        if self._all is None:  # last resort: load everything once
            self._all = self.tif.series[0].asarray().reshape((self.n_frames,) + (
                (self.height, self.width, -1) if self.rgb else (self.height, self.width)))
        return self._all[i]

    def intensity_range(self) -> tuple[float, float]:
        """One brightness range for the whole stack (sampled), so 16-bit video doesn't flicker."""
        if self._range is None:
            idx = np.unique(np.linspace(1, self.n_frames, min(20, self.n_frames)).astype(int))
            sample = np.stack([self.raw(int(i)).astype(np.float32) for i in idx])
            lo, hi = np.percentile(sample, (0.5, 99.8))
            self._range = (float(lo), float(max(hi, lo + 1e-6)))
        return self._range

    def frame(self, frame: int) -> np.ndarray:
        a = self.raw(frame)
        return to_bgr8(a, None if a.dtype == np.uint8 else self.intensity_range())

    def close(self):
        self._mm = None
        if self._base is not None:
            mm = getattr(self._base, "_mmap", None)
            self._base = None
            if mm is not None:
                try:
                    mm.close()
                except (BufferError, ValueError):
                    pass  # a view is still alive somewhere; GC will release it
        self.tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class VideoSource:
    """Frames of a video file as BGR uint8, numbered like MTrackJ: frame f is video frame f-1
    (checked on the Hermissenda videos: the overlay "F# 3274" is at video index 3273).

    Reading forwards is fast (frames are decoded in order); a jump backwards or far ahead seeks.
    """

    grid = (1, 1)
    SEEK_AHEAD = 300  # read forward instead of seeking when the target is this close

    def __init__(self, path: Path):
        import cv2
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise OSError(f"cannot open video {self.path}")
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.dtype, self.rgb, self._mm = np.dtype("uint8"), True, None
        self._next = 0  # index of the frame the next read() returns
        self._last = (None, None)

    def frame(self, frame: int) -> np.ndarray:
        import cv2
        i = frame - 1
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {frame} outside 1..{self.n_frames}")
        if self._last[0] == i:
            return self._last[1]
        if i < self._next or i - self._next > self.SEEK_AHEAD:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self._next = i
        while self._next < i:  # skip forward without decoding into an array
            self.cap.grab()
            self._next += 1
        ok, img = self.cap.read()
        if not ok:
            raise OSError(f"{self.path.name}: could not read frame {frame}")
        self._next = i + 1
        self._last = (i, img)
        return img

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def Stack(path: Path):  # noqa: N802  (kept as the name every step already uses)
    """Open a TIF stack or a video, whichever `path` is."""
    return VideoSource(path) if Path(path).suffix.lower() in VIDEO_EXTS else TifStack(path)


def to_bgr8(a: np.ndarray, rng: tuple[float, float] | None = None) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype != np.uint8:
        lo, hi = rng if rng is not None else np.percentile(a, (0.5, 99.8))
        a = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return np.repeat(a[:, :, None], 3, axis=2)
    if a.shape[2] == 4:
        a = a[:, :, :3]
    return a[:, :, ::-1].copy()  # RGB -> BGR for OpenCV / ultralytics


def crop_cam(montage: np.ndarray, cam: int, grid: tuple = (GRID_COLS, GRID_ROWS)) -> np.ndarray:
    cols, rows = grid
    if (cols, rows) == (1, 1):
        return montage
    h, w = montage.shape[:2]
    cw, ch = w // cols, h // rows
    r, c = divmod(cam, cols)
    return montage[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]


def cam_size(width: int, height: int, grid: tuple = (GRID_COLS, GRID_ROWS)) -> tuple[int, int]:
    return width // grid[0], height // grid[1]


# --------------------------------------------------------------------------- degradation

def degrade(img: np.ndarray, kind: str | None, level: float) -> np.ndarray:
    """Make a camera crop worse, for the 'how bad can the imagery get' experiment."""
    import cv2
    if (not kind or (kind in ("blur", "noise") and level == 0)
            or (kind in ("downscale", "contrast") and level == 1)
            or (kind == "jpeg" and level >= 100)):
        return img
    if kind == "blur":  # Gaussian sigma in pixels
        return cv2.GaussianBlur(img, (0, 0), float(level))
    if kind == "noise":  # Gaussian noise std in grey levels (seeded from the image: repeatable)
        rng = np.random.default_rng(int(img.sum()) % 2**32)
        n = rng.normal(0, level, img.shape[:2])[:, :, None]
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if kind == "downscale":  # shrink by factor, then back up: fewer real pixels on the slug
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, int(w / level)), max(1, int(h / level))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "contrast":  # keep this fraction of the contrast around the mean
        m = img.mean()
        return np.clip((img.astype(np.float32) - m) * level + m, 0, 255).astype(np.uint8)
    if kind == "jpeg":  # JPEG quality 1..100
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(f"unknown degradation {kind}")
