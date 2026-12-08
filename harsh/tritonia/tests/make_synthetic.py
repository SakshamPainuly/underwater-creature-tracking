"""Make a tiny fake dataset in the professor's format, to test the pipeline end to end.

    python tritonia/tests/make_synthetic.py --out /tmp/tritonia_fake

Writes three days of 1056x480 6-camera montage TIF stacks with bright blobs ("slugs")
crawling over a noisy floor, plus MTrackJ .mdf files with gaps in the clicks, like the
real annotations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def make_day(path: Path, n_frames: int, seed: int, flaws: bool = False):
    import cv2
    import tifffile
    rng = np.random.default_rng(seed)
    W, H, cw, ch = 1056, 480, 352, 240
    slugs = []
    for cam in range(6):
        r, c = divmod(cam, 3)
        for _ in range(rng.integers(1, 4)):
            x0 = c * cw + rng.uniform(40, cw - 40)
            y0 = r * ch + rng.uniform(40, ch - 40)
            v = rng.normal(0, 1.5, 2)
            slugs.append((cam, x0, y0, v, rng.integers(1, n_frames // 3), rng.integers(2 * n_frames // 3, n_frames)))
    frames, tracks = [], {i: [] for i in range(len(slugs))}
    for f in range(1, n_frames + 1):
        img = np.clip(rng.normal(60, 12, (H, W)), 0, 255).astype(np.uint8)
        for i, (cam, x0, y0, v, start, end) in enumerate(slugs):
            if not start <= f <= end:
                continue
            r, c = divmod(cam, 3)
            x = np.clip(x0 + v[0] * (f - start), c * cw + 12, (c + 1) * cw - 12)
            y = np.clip(y0 + v[1] * (f - start), r * ch + 12, (r + 1) * ch - 12)
            cv2.ellipse(img, (int(x), int(y)), (8, 5), 30, 0, 360, 200, -1)
            # flaws=True mimics the real labels: some slugs are only clicked from a quarter of
            # the way in (unlabelled before), and some first clicks land ~45 px off the slug
            click_from = start + n_frames // 4 if flaws and i % 3 == 0 else start
            if f < click_from:
                continue
            # annotator skips clicks while "resting": click ~1 in 3 frames
            if f in (click_from, end) or rng.random() < 0.35:
                cx = x + 45 if flaws and i % 4 == 1 and not tracks[i] else x
                tracks[i].append((cx, y, f))
        frames.append(img)
    tifffile.imwrite(path, np.stack(frames), imagej=True)
    lines = ["MTrackJ 1.5.0 Data File", "Displaying true true true 1 2 0 0 100 10 0 0 0 2 1 12 0 true false false false",
             "Assembly 1 FF0000", "Cluster 1 FF0000"]
    for tid, pts in tracks.items():
        if not pts:
            continue
        lines.append(f"Track {tid + 1} FF0000 true")
        lines += [f"Point {k + 1} {x:.1f} {y:.1f} 1.0 {float(f)} 1.0" for k, (x, y, f) in enumerate(pts)]
    lines.append("End of MTrackJ Data File")
    Path(str(path) + ".mdf").write_text("\n".join(lines) + "\n")


def make_video_day(path: Path, n_frames: int, seed: int, flaws: bool = False, w: int = 960, h: int = 540,
                   click_every: int = 20):
    """A fake Hermissenda-style video: one camera, 1 frame per 'second', slow slugs on texture,
    the "30X F# <frame>" label bottom-left (as in the real videos), clicks every 20 frames.
    Writes X.mp4, X.mp4.mdf (MTrackJ) and X_PT.csv like the real data."""
    import cv2
    rng = np.random.default_rng(100 + seed)
    tex = cv2.GaussianBlur(rng.normal(90, 30, (h, w)).astype(np.float32), (0, 0), 3)
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    slugs = []
    for _ in range(rng.integers(2, 5)):
        start = int(rng.integers(0, n_frames // 3))
        slugs.append({"p": rng.uniform([60, 60], [w - 60, h - 60]), "v": rng.normal(0, 0.5, 2),
                      "start": start, "end": int(rng.integers(2 * n_frames // 3, n_frames))})
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    tracks = {i: [] for i in range(len(slugs))}
    for f in range(1, n_frames + 1):
        img = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
        for i, sl in enumerate(slugs):
            if not sl["start"] <= f <= sl["end"]:
                continue
            sl["v"] = 0.97 * sl["v"] + rng.normal(0, 0.08, 2)
            sl["p"] = np.clip(sl["p"] + sl["v"], 30, [w - 30, h - 60])
            x, y = sl["p"]
            cv2.ellipse(img, (int(x), int(y)), (14, 8), 20, 0, 360, (150, 210, 170), -1)
            click_from = sl["start"] + n_frames // 4 if flaws and i % 3 == 0 else sl["start"]
            if f >= click_from and (f - click_from) % click_every == 0:
                cx = x + 80 if flaws and i % 4 == 1 and not tracks[i] else x
                tracks[i].append((cx, y, f))
        cv2.putText(img, f"30X F# {f}", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        writer.write(img)
    writer.release()
    lines = ["MTrackJ 1.5.1 Data File", "Displaying true true true 0 2 0 0 45 10 3 0 0 2 1 12 0 true true true false",
             "Assembly 1 FF0000", "Cluster 1 FF0000"]
    csv = ["Nr,TID,PID,x [pixel],y [pixel],t [sec],I [val]"]
    n = 0
    for tid, pts in tracks.items():
        if not pts:
            continue
        lines.append(f"Track {tid + 1} FF0000 true")
        for k, (x, y, f) in enumerate(pts):
            lines.append(f"Point {k + 1} {x:.3f} {y:.3f} 1.0 {float(f)} 1.0")
            n += 1
            csv.append(f"{n},{tid + 1},{k + 1},{x:.3f},{y:.3f},{f - 1},100")
    lines.append("End of MTrackJ Data File")
    Path(str(path) + ".mdf").write_text("\n".join(lines) + "\n")
    Path(str(path)[:-4] + "_PT.csv").write_text("\n".join(csv) + "\n")


VIDEO_NAMES = ["DEP_20240619_OHT_01_C2", "DEP_20240619_OHT_02_B4", "DEP_20240620_OHT_01_C5",
               "DEP_20240620_OHT_04_B1", "DEP_20240621_OHT_03_B1", "DEP_20240622_OHT_02_C2"]


def make_fake_dataset(out: Path, frames: int = 60, flaws: bool = False, kind: str = "tif") -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if kind == "video":
        for i, name in enumerate(VIDEO_NAMES):
            make_video_day(out / f"{name}.mp4", frames, seed=i, flaws=flaws)
    else:
        for i, day in enumerate(["20130101all_15spf", "20130102all_15spf", "20130103all_15spf"]):
            make_day(out / f"{day}.tif", frames, seed=i, flaws=flaws)
    print(f"Fake {kind} data in {out}" + (" (with realistic label flaws)" if flaws else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--flaws", action="store_true", help="add late-start tracks and misplaced first clicks")
    ap.add_argument("--kind", choices=["tif", "video"], default="tif")
    a = ap.parse_args()
    make_fake_dataset(a.out, a.frames, a.flaws, a.kind)


if __name__ == "__main__":
    main()
