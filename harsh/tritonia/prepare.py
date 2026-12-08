"""Step 2: split into train/val/test, clean + gap-fill the tracks, write YOLO images + labels.

    python tritonia/prepare.py --data D:/tritonia_raw --work D:/tritonia_work --box 20 --stride 4

Outputs in <work>:
  splits.json          day (or day#camera) -> train/val/test. Written once, then locked.
                       --splits-from copies another run's split (e.g. v1's) so results compare.
  gt/<day>.csv         cleaned, filled ground truth for every frame (cam, frame, gt_id, x, y, clicked)
  gt/<day>_zones.json  unlabelled zones (see common.unlabelled_zones), ignored when scoring
  yolo/images|labels/{train,val}/  one PNG per camera crop, YOLO box centred on each slug
  yolo/data.yaml       dataset file for train.py   (--crops-dir puts yolo/ elsewhere, e.g. /tmp on Kaggle)
  meta.json            settings used (box size, gap limit, stride, schema ...) and the dataset signature

Only crops that contain at least one labelled slug are written. Frames outside every
track were never checked by the annotator, so treating them as "no slug" would teach
the model that real slugs are background. For the same reason, unlabelled zones are
painted over (filled with the crop's median grey) in the training crops.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from common import (N_CAMS, SCHEMA, Stack, active_zones, build_gt, cam_size, crop_cam, dataset_signature, find_days,
                    load_json, make_splits, parse_mdf, resolve_profile, safe, save_json, split_of, unlabelled_zones)

SPLITS = ("train", "val", "test")


def write_gt(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cam", "frame", "gt_id", "x", "y", "clicked", "track"])
        w.writeheader()
        w.writerows(rows)


def mask_zones(crop: np.ndarray, zones: list[dict], boxes: list[tuple]) -> tuple[np.ndarray, int]:
    """Paint unlabelled zones grey, but never over a labelled slug's box."""
    if not zones:
        return crop, 0
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), bool)
    for z in zones:
        m |= (xx - z["x"]) ** 2 + (yy - z["y"]) ** 2 <= z["r"] ** 2
    for x1, y1, x2, y2 in boxes:
        m[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = False
    if not m.any():
        return crop, 0
    out = crop.copy()
    out[m] = np.median(crop.reshape(-1, crop.shape[2]), axis=0).astype(crop.dtype)
    return out, 1


def day_gt(tif: Path, mdf: Path, prof: dict, mode: str = "v2"):
    """Ground truth + unlabelled zones for one file. mode "v1" reproduces the original pipeline's
    labels for the comparison: every click kept, long gaps always cut."""
    v2 = mode == "v2"
    with Stack(tif) as s:
        rows, stats = build_gt(parse_mdf(mdf), s.width, s.height, s.n_frames, prof["max_gap"],
                               rest_px=prof["rest_px"] if v2 else 0.0, jump_px=prof["jump_px"],
                               grid=s.grid, speed_px=prof["speed_px"], clean=v2)
        zones = unlabelled_zones(rows, s.n_frames, *cam_size(s.width, s.height, s.grid), radius=prof["box"],
                                 edge_px=prof["edge_px"], margin=prof["zone_margin"])
        return rows, stats, zones, s.n_frames


def load_pseudo(path: Path) -> list[dict]:
    """Pseudo-labels written by pseudolabel.py (same columns as gt/<day>.csv)."""
    if not Path(path).exists():
        return []
    with open(path) as fh:
        return [{"cam": int(r["cam"]), "frame": int(r["frame"]), "gt_id": int(r["gt_id"]), "x": float(r["x"]),
                 "y": float(r["y"]), "clicked": 0, "track": int(r["track"]), "pseudo": True}
                for r in csv.DictReader(fh)]


def process_day(day: str, tif: str, mdf: str, splits: dict, work: str, prof: dict, mode: str, mask: bool,
                crops: str, pseudo: bool = False) -> dict:
    import cv2
    work, crops = Path(work), Path(crops)
    box, stride, ext = prof["box"], prof["stride"], prof.get("crop_ext", ".png")
    rows, stats, zones, n_frames = day_gt(Path(tif), Path(mdf), prof, mode)
    write_gt(work / "gt" / f"{safe(day)}.csv", rows)
    save_json(work / "gt" / f"{safe(day)}_zones.json", {"n_frames": n_frames, "zones": zones})
    counts = {sp: {"images": 0, "boxes": 0} for sp in ("train", "val")}
    masked = 0
    cam_split = {c: split_of(splits, day, c) for c in range(N_CAMS)}
    by_frame: dict[int, dict[int, list]] = {}
    for r in rows:
        if cam_split[r["cam"]] in ("train", "val"):
            by_frame.setdefault(r["frame"], {}).setdefault(r["cam"], []).append(r)
    n_pseudo = 0
    if pseudo:  # self-training: the teacher's extra labels, on TRAINING images only (never val/test)
        for r in load_pseudo(work / "gt" / f"{safe(day)}_pseudo.csv"):
            if cam_split[r["cam"]] == "train":
                by_frame.setdefault(r["frame"], {}).setdefault(r["cam"], []).append(r)
                n_pseudo += 1
    frames = sorted(by_frame)
    first = frames[0] if frames else 1
    with Stack(Path(tif)) as s:
        for f in frames:
            if (f - first) % stride:
                continue
            montage = s.frame(f)
            for cam, pts in by_frame[f].items():
                sp = cam_split[cam]
                crop = crop_cam(montage, cam, s.grid)
                h, w = crop.shape[:2]
                lines, boxes = [], []
                for p in pts:
                    x1, y1 = max(0.0, p["x"] - box / 2), max(0.0, p["y"] - box / 2)
                    x2, y2 = min(float(w), p["x"] + box / 2), min(float(h), p["y"] + box / 2)
                    if x2 - x1 < 2 or y2 - y1 < 2:
                        continue
                    boxes.append((x1, y1, x2, y2))
                    lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                                 f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                if not lines:
                    continue
                if mask:
                    crop, k = mask_zones(crop, active_zones(zones, cam, f), boxes)
                    masked += k
                img_dir = crops / "images" / sp
                lab_dir = crops / "labels" / sp
                img_dir.mkdir(parents=True, exist_ok=True)
                lab_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{safe(day)}_c{cam}_f{f:05d}"
                params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else []
                cv2.imwrite(str(img_dir / f"{stem}{ext}"), crop, params)
                (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                counts[sp]["images"] += 1
                counts[sp]["boxes"] += len(lines)
    return {"day": day, "cams": {c: v for c, v in cam_split.items()}, "gt_points": len(rows),
            "train_images": counts["train"]["images"], "val_images": counts["val"]["images"],
            "boxes": counts["train"]["boxes"] + counts["val"]["boxes"], "unlabelled_zones": len(zones),
            "crops_masked": masked, "pseudo_points_used": n_pseudo, **stats}


def prepare_settings(prof: dict, mask: bool, mode: str = "v2", pseudo: bool = False) -> dict:
    """Everything the training crops depend on (compared to decide whether to rebuild/retrain)."""
    s = {"profile": prof, "mask": bool(mask and mode == "v2"), "mode": mode, "schema": SCHEMA}
    if pseudo:
        s["pseudo"] = pseudo  # the pseudo-label fingerprint: new pseudo-labels -> rebuild + retrain
    return s


def run_prepare(data, work, profile="auto", box=None, stride=None, max_gap=None, val=0.15, test=0.15, seed=0,
                workers=4, resplit=False, splits_from=None, mask=True, crops_dir=None, mode="v2", pseudo=False):
    data, work = Path(data), Path(work)
    crops = Path(crops_dir) if crops_dir else work / "yolo"
    days = {d.day: d for d in find_days(data) if d.tif and d.mdf}
    if not days:
        raise SystemExit("No file has both media (TIF/video) and an .mdf. Run audit.py first.")
    prof = resolve_profile(list(days.values()), profile, box=box, stride=stride, max_gap=max_gap)
    mask = bool(mask and mode == "v2")
    print(f"Profile {prof['name']} ({mode}): box {prof['box']} px, stride {prof['stride']} frames, "
          f"max gap {prof['max_gap']} frames, cameras per file {prof['grid'][0] * prof['grid'][1]}")

    split_path = work / "splits.json"
    splits = None if resplit else load_json(split_path)
    if splits is None and splits_from and Path(splits_from).exists():
        splits = load_json(splits_from)
        save_json(split_path, splits)
        print(f"Copied the locked split from {splits_from} (same val/test days as that run)")
    if splits is None:
        cam_points = {c: 0 for c in range(N_CAMS)}
        if len(days) < 3:  # camera fallback needs to know which cameras have tracks
            for d in days.values():
                for r in day_gt(d.tif, d.mdf, prof, mode)[0]:
                    cam_points[r["cam"]] += 1
        splits = make_splits(list(days), val, test, seed, cam_points)
        save_json(split_path, splits)
        print(f"New split written to {split_path}")
    else:
        print(f"Using locked split {split_path}")
    known = {k.rsplit("#c", 1)[0] for k in splits}
    new = sorted(set(days) - known)
    if new:
        print(f"WARNING: {len(new)} day(s) not in the locked split are skipped: {new[:5]}")
    for sp in SPLITS:
        print(f"  {sp}: {sum(v == sp for v in splits.values())} {'day-cameras' if any('#c' in k for k in splits) else 'days'}")

    jobs, results = [d for d in sorted(days) if d in known], []
    settings = prepare_settings(prof, mask, mode, pseudo)
    meta = load_json(work / "meta.json", {})
    meta.update({**settings, "box": prof["box"], "stride": prof["stride"], "max_gap": prof["max_gap"],
                 "data": str(data), "crops_dir": str(crops),
                 "signature": dataset_signature(settings, splits, jobs)})
    shutil.rmtree(crops, ignore_errors=True)  # full rebuild: no stale crops from older settings
    save_json(work / "meta.json", meta)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(process_day, d, str(days[d].tif), str(days[d].mdf), splits, str(work), prof, mode,
                          mask, str(crops), pseudo) for d in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r['day']}: train crops {r['train_images']}, val crops {r['val_images']}, "
                  f"zones {r['unlabelled_zones']}, misplaced clicks dropped {r['outlier_clicks_dropped']}")

    tot = {sp: sum(r[f"{sp}_images"] for r in results) for sp in ("train", "val")}
    if not tot["train"] or not tot["val"]:
        raise SystemExit(f"Prepared {tot['train']} train and {tot['val']} val crops: training needs both. "
                         "Check audit.csv: do the train/val days have tracks?")
    root = crops.resolve()
    (root / "data.yaml").write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: slug\n")
    save_json(work / "prepare_report.json", sorted(results, key=lambda r: r["day"]))
    print(f"Done. Train crops {tot['train']}, val crops {tot['val']}, "
          f"crops with masked zones {sum(r['crops_masked'] for r in results)}"
          + (f", pseudo-label points used {sum(r['pseudo_points_used'] for r in results)}" if pseudo else "")
          + f". Dataset: {root / 'data.yaml'}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--profile", default="auto", help="auto (by file type), tritonia_tif or hermissenda_mp4")
    ap.add_argument("--mode", default="v2", choices=["v2", "v1"], help="v1 = original labels, for comparison")
    ap.add_argument("--box", type=int, help="box side in camera pixels (default: from the profile)")
    ap.add_argument("--stride", type=int,
                    help="keep every Nth labelled frame for training (4 = one per minute); "
                         "neighbouring 15 s frames are near-identical")
    ap.add_argument("--max-gap", type=int,
                    help="longer gaps are cut unless the slug moved < 15 px across them (240 = 1 h)")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="days processed in parallel")
    ap.add_argument("--resplit", action="store_true",
                    help="throw away splits.json and make a new one (unlocks the test set: avoid)")
    ap.add_argument("--splits-from", type=Path, help="copy this splits.json (e.g. v1's) if none exists yet")
    ap.add_argument("--no-mask", dest="mask", action="store_false", help="don't paint over unlabelled zones")
    ap.add_argument("--crops-dir", type=Path, help="where to write YOLO crops (default <work>/yolo)")
    a = ap.parse_args()
    run_prepare(**vars(a))


if __name__ == "__main__":
    main()
