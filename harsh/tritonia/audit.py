"""Step 1: check the downloaded data before doing anything else.

    python tritonia/audit.py --data D:/tritonia_raw --work D:/tritonia_work --previews 3

Works for both kinds of data (picked automatically, see common.PROFILES):
  * Tritonia TIF stacks (6-camera montage, one frame per 15 s)
  * Hermissenda MP4 videos (one camera, 1920x1080, one frame per second)

Writes <work>/audit/audit.csv (one row per file), audit.json (summary) and, with
--previews N, frame PNGs with the clicks drawn so you can check coordinates and the box size.

v2: also reports misplaced clicks, jump cuts, duplicate file names and "unlabelled zones"
(tracks that start late / end early in mid-picture), and draws zone_*.png previews:
the frame just before a late-starting track, with the spot circled. If a slug is
already sitting in the circle, that slug was unlabelled there; v2 masks such spots.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from common import (Stack, build_gt, cam_size, crop_cam, find_days, parse_mdf, resolve_profile, safe, save_json,
                    unlabelled_zones)


def _gt(s, mdf: Path, prof: dict):
    return build_gt(parse_mdf(mdf), s.width, s.height, s.n_frames, prof["max_gap"], prof["rest_px"],
                    prof["jump_px"], grid=s.grid, speed_px=prof["speed_px"])


def _zones(s, gt: list, prof: dict) -> list:
    return unlabelled_zones(gt, s.n_frames, *cam_size(s.width, s.height, s.grid), radius=prof["box"],
                            edge_px=prof["edge_px"], margin=prof["zone_margin"])


def audit_day(d, prof: dict) -> dict:
    row = {"day": d.day, "media": str(d.media or ""), "mdf": str(d.mdf or ""), "problems": []}
    s = None
    if d.media:
        row["media_gb"] = round(d.media.stat().st_size / 1e9, 2)
        try:
            s = Stack(d.media)
            row.update(width=s.width, height=s.height, frames=s.n_frames, dtype=str(s.dtype),
                       cameras=s.grid[0] * s.grid[1])
            s.frame(1), s.frame(s.n_frames)  # can we actually read first and last?
            if s.width % s.grid[0] or s.height % s.grid[1]:
                row["problems"].append(f"size {s.width}x{s.height} does not split into a {s.grid} grid")
        except Exception as e:  # noqa: BLE001
            row["problems"].append(f"media unreadable: {e}")
            s = None
    else:
        row["problems"].append("no TIF/video")
    if d.mdf:
        try:
            tracks = parse_mdf(d.mdf)
            pts = np.concatenate(list(tracks.values())) if tracks else np.zeros((0, 3))
            spans = sum(int(t[-1, 0] - t[0, 0] + 1) for t in tracks.values())
            gaps = np.asarray(np.concatenate([np.diff(t[:, 0]) - 1 for t in tracks.values()]) if tracks else [])
            gaps = gaps[gaps > 0]
            per_frame = np.bincount(pts[:, 0].astype(int)) if len(pts) else [0]
            row.update(tracks=len(tracks), points=len(pts),
                       first_frame=int(pts[:, 0].min()) if len(pts) else None,
                       last_frame=int(pts[:, 0].max()) if len(pts) else None,
                       click_fill=round(len(pts) / spans, 3) if spans else None,
                       gaps=len(gaps), median_gap=float(np.median(gaps)) if len(gaps) else 0,
                       max_gap=int(gaps.max()) if len(gaps) else 0,
                       gaps_over_limit=int((gaps > prof["max_gap"]).sum()),
                       max_slugs_per_frame=int(np.max(per_frame)))
            if s is not None:
                gt, st = _gt(s, d.mdf, prof)
                row.update(gt_points_after_fill=len(gt), **st)
                n_cams = s.grid[0] * s.grid[1]
                cams = np.bincount([g["cam"] for g in gt], minlength=n_cams) if gt else np.zeros(n_cams)
                row["points_per_cam"] = "/".join(str(int(c)) for c in cams)
                row["unlabelled_zones"] = len(_zones(s, gt, prof))
                if st["dropped_past_last_frame"]:
                    row["problems"].append("clicks past the last frame")
                if st["dropped_out_of_image"]:
                    row["problems"].append("clicks outside the image")
        except Exception as e:  # noqa: BLE001
            row["problems"].append(f".mdf unreadable: {e}")
    else:
        row["problems"].append("no .mdf (unlabelled)")
    if s is not None:
        s.close()
    row["problems"] = "; ".join(row["problems"])
    return row


def _scale(s) -> float:
    """Preview scale: small TIF montages are enlarged, HD video is shrunk."""
    return 2.0 if s.width <= 1200 and s.grid != (1, 1) else 1.0 if s.width <= 1200 else 0.6


def preview_zones(d, out: Path, prof: dict, n: int = 6) -> int:
    """Side-by-side close-ups: before a late track start (or after an early end) and at the
    start/end itself, zone circled. A slug inside the circle on the left image = a slug the
    annotator didn't click."""
    import cv2
    with Stack(d.media) as s:
        gt, _ = _gt(s, d.mdf, prof)
        zones = _zones(s, gt, prof)
        offset = max(10, int(30 / prof["seconds_per_frame"]))
        for z in zones[:n]:
            edge = z["before"] or z["after"]
            other = max(1, edge - offset) if z["before"] else min(s.n_frames, edge + offset)
            tiles = []
            for f, label in ((other, "unlabelled?"), (edge, "first click" if z["before"] else "last click")):
                crop = crop_cam(s.frame(f), z["cam"], s.grid)
                half = int(max(4 * z["r"], 60))
                x0, y0 = max(0, int(z["x"]) - half), max(0, int(z["y"]) - half)
                win = crop[y0:y0 + 2 * half, x0:x0 + 2 * half]
                k = 400 / max(win.shape[:2])
                win = cv2.resize(win, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
                cv2.circle(win, (int((z["x"] - x0) * k), int((z["y"] - y0) * k)), int(z["r"] * k), (0, 220, 255), 2)
                cv2.putText(win, f"frame {f}: {label}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                tiles.append(win)
            h = min(t.shape[0] for t in tiles)
            kind = "start" if z["before"] else "end"
            cv2.imwrite(str(out / f"zone_{safe(d.day)}_cam{z['cam']}_track{z['track']}_{kind}.png"),
                        np.hstack([t[:h] for t in tiles]))
    return len(zones)


def preview(d, out: Path, prof: dict, n: int = 4):
    import cv2
    box = prof["box"]
    with Stack(d.media) as s:
        gt, _ = _gt(s, d.mdf, prof)
        if not gt:
            return
        frames = sorted({g["frame"] for g in gt})
        picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, n)]
        cols, rows = s.grid
        cw, ch = s.width // cols, s.height // rows
        k = _scale(s)
        for f in picks:
            img = s.frame(f)
            big = img.copy() if k == 1 else cv2.resize(
                img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
            for g in (g for g in gt if g["frame"] == f):
                r, c = divmod(g["cam"], cols)
                x, y = (g["x"] + c * cw) * k, (g["y"] + r * ch) * k
                colour = (0, 0, 255) if g["clicked"] else (0, 220, 255)
                half = box / 2 * k
                cv2.rectangle(big, (int(x - half), int(y - half)), (int(x + half), int(y + half)), colour, 2)
                cv2.putText(big, str(g["gt_id"]), (int(x + half + 2), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
            for j in range(1, cols):
                cv2.line(big, (int(j * cw * k), 0), (int(j * cw * k), big.shape[0]), (255, 255, 255), 1)
            if rows > 1:
                cv2.line(big, (0, int(ch * k)), (big.shape[1], int(ch * k)), (255, 255, 255), 1)
            cv2.putText(big, f"{d.day} frame {f}  red=clicked  yellow=filled  box={box}px", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imwrite(str(out / f"{safe(d.day)}_f{f:05d}.png"), big)


def run_audit(data, work, max_gap=None, box=None, previews=0, profile="auto"):
    data, work = Path(data), Path(work)
    out = work / "audit"
    out.mkdir(parents=True, exist_ok=True)
    dups: list = []
    days = find_days(data, dups)
    if not days:
        raise SystemExit(f"No TIF, video or .mdf files under {data}")
    prof = resolve_profile([d for d in days if d.media], profile, box=box, max_gap=max_gap)
    print(f"Profile: {prof['name']} (box {prof['box']} px, {prof['seconds_per_frame']} s per frame)")
    rows = []
    for i, d in enumerate(days, 1):
        r = audit_day(d, prof)
        rows.append(r)
        print(f"[{i}/{len(days)}] {d.day}: frames={r.get('frames')} tracks={r.get('tracks')} "
              f"points={r.get('points')} {r['problems']}")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "day", k))
    with open(out / "audit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    labelled = [r for r in rows if r.get("tracks") and r.get("frames")]
    summary = {
        "profile": prof["name"],
        "files_found": len(rows),
        "files_labelled_and_readable": len(labelled),
        "media_without_mdf": sum(1 for d in days if d.media and not d.mdf),
        "mdf_without_media": sum(1 for d in days if d.mdf and not d.media),
        "total_media_gb": round(sum(r.get("media_gb", 0) for r in rows), 1),
        "total_tracks": sum(r.get("tracks", 0) for r in labelled),
        "total_clicks": sum(r.get("points", 0) for r in labelled),
        "total_gt_points_after_fill": sum(r.get("gt_points_after_fill", 0) for r in labelled),
        "sizes": sorted({f"{r['width']}x{r['height']}" for r in rows if r.get("width")}),
        "files_with_problems": [r["day"] for r in rows if r["problems"] and r.get("tracks")],
        "misplaced_clicks_dropped": sum(r.get("outlier_clicks_dropped", 0) for r in labelled),
        "tracks_cut_at_jumps": sum(r.get("jump_cuts", 0) for r in labelled),
        "unlabelled_zones": sum(r.get("unlabelled_zones", 0) for r in labelled),
        "duplicate_file_names_skipped": dups,
    }
    summary["days_with_problems"] = summary["files_with_problems"]  # older name used by notebooks
    save_json(out / "audit.json", summary)
    for k, v in summary.items():
        if k != "days_with_problems":
            print(f"{k}: {v}")

    for d in [d for d in days if d.media and d.mdf][:previews]:
        preview(d, out, prof)
        preview_zones(d, out, prof)
    print(f"\nWrote {out / 'audit.csv'}" + (f" and previews in {out}" if previews else ""))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with the TIFs/videos and .mdf files")
    ap.add_argument("--work", required=True, type=Path, help="output folder for everything this pipeline makes")
    ap.add_argument("--profile", default="auto", help="auto (by file type), tritonia_tif or hermissenda_mp4")
    ap.add_argument("--max-gap", type=int, help="override the profile's gap limit (frames)")
    ap.add_argument("--box", type=int, help="override the profile's box size (px)")
    ap.add_argument("--previews", type=int, default=0, help="draw previews for this many labelled files")
    a = ap.parse_args()
    run_audit(**vars(a))


if __name__ == "__main__":
    main()
