"""Step 5: score tracks against the gap-filled ground truth.

    python tritonia/evaluate.py --work D:/tritonia_work --pred D:/tritonia_work/tracks/val --dist 10

The labels are points, so a prediction matches a slug when its box centre is within
--dist camera pixels of the slug's point. Reported (standard multi-object tracking metrics):
  MOTA        1 - (misses + false positives + ID switches) / ground-truth points
  IDF1        how long each slug keeps one consistent ID (best for "did we track it")
  ID switches times a slug's predicted ID changed
  precision / recall of the per-frame matches
  click_recall share of the annotator's actual clicks that were found (no filled points), each checked
              at the nearest tracked frame

By default only frames where that camera has at least one labelled slug are scored:
elsewhere nobody checked for slugs, so a detection there cannot be called wrong. v2 still
reports preds_per_unlabelled_frame, so false alarms in those frames are visible.

v2: detections inside "unlabelled zones" (where a track starts late / ends early in
mid-picture, see common.unlabelled_zones) are ignored rather than counted as false
positives, because a real but unclicked slug was most likely there.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from common import N_CAMS, active_zones, get_profile, load_json, safe, save_json

BIG = 1e9


def load_gt(path: Path):
    gt = defaultdict(lambda: defaultdict(list))  # cam -> frame -> [(id, x, y, clicked)]
    with open(path) as fh:
        for r in csv.DictReader(fh):
            gt[int(r["cam"])][int(r["frame"])].append(
                (int(r["gt_id"]), float(r["x"]), float(r["y"]), int(r["clicked"])))
    return gt


def merge_added(gt, path: Path) -> int:
    """Add reviewer-confirmed slugs (review.py) to `gt`, on already-labelled frames only. Returns points added."""
    if not Path(path).exists():
        return 0
    n = 0
    for cam, frames in load_gt(path).items():
        for f, pts in frames.items():
            if f in gt[cam]:
                gt[cam][f].extend(pts)
                n += len(pts)
    return n


def track_stats(dets: list) -> dict:
    """dets: [(frame, cx, cy, conf)] of one track. Length, mean confidence, median speed (px/frame)."""
    dets = sorted(dets)
    speeds = [np.hypot(b[1] - a[1], b[2] - a[2]) / max(b[0] - a[0], 1) for a, b in zip(dets, dets[1:])]
    return {"n": len(dets), "conf": float(np.mean([d[3] for d in dets])),
            "speed": float(np.median(speeds)) if speeds else 0.0}


def keep_track(st: dict, flt: dict | None) -> bool:
    """Track filter: slugs are slow and stay for minutes; fish and flicker are fast or brief."""
    if not flt:
        return True
    return (st["n"] >= flt.get("min_len", 1) and st["conf"] >= flt.get("min_conf", 0.0)
            and (flt.get("max_speed") is None or st["speed"] <= flt["max_speed"]))


def load_pred(path: Path, track_filter: dict | None = None):
    """cam -> frame -> [(id, cx, cy)], optionally dropping tracks that fail `track_filter`
    ({"min_len": detections, "max_speed": px per video frame, "min_conf": mean confidence})."""
    tracks = defaultdict(list)  # (cam, id) -> [(frame, cx, cy, conf)]
    with open(path) as fh:
        for r in csv.DictReader(fh):
            cx = (float(r["x1"]) + float(r["x2"])) / 2
            cy = (float(r["y1"]) + float(r["y2"])) / 2
            tracks[(int(r["cam"]), int(r["track_id"]))].append((int(r["frame"]), cx, cy, float(r["conf"])))
    pr = defaultdict(lambda: defaultdict(list))
    for (cam, tid), dets in tracks.items():
        if keep_track(track_stats(dets), track_filter):
            for f, cx, cy, _ in dets:
                pr[cam][f].append((tid, cx, cy))
    return pr


def score_sequence(gt_frames: dict, pr_frames: dict, frames: list[int], thr: float) -> dict:
    """CLEAR-MOT (MOTA, ID switches) and IDF1 for one camera of one day, point distance."""
    tp = fp = fn = idsw = n_gt = n_pr = 0
    clicks = clicks_found = 0
    last_match: dict[int, int] = {}      # gt id -> pred id it was last matched to
    prev: dict[int, int] = {}            # matches in the previous scored frame
    pair_counts: dict[tuple, int] = defaultdict(int)
    gt_count: dict[int, int] = defaultdict(int)
    pr_count: dict[int, int] = defaultdict(int)
    for f in frames:
        g = gt_frames.get(f, [])
        p = pr_frames.get(f, [])
        n_gt += len(g)
        n_pr += len(p)
        for gi in g:
            gt_count[gi[0]] += 1
        for pi in p:
            pr_count[pi[0]] += 1
        if g and p:
            ga = np.array([[x, y] for _, x, y, _ in g])
            pa = np.array([[x, y] for _, x, y in p])
            d = np.linalg.norm(ga[:, None] - pa[None], axis=2)
        else:
            d = np.zeros((len(g), len(p)))
        # IDF1 bookkeeping: every gt/pred pair close enough in this frame
        for i, j in zip(*np.nonzero(d <= thr)):
            pair_counts[(g[i][0], p[j][0])] += 1
        # CLEAR-MOT: keep last frame's matches if still valid, then Hungarian for the rest
        matched = {}
        gid_idx = {gg[0]: i for i, gg in enumerate(g)}
        pid_idx = {pp[0]: j for j, pp in enumerate(p)}
        for gid, pid in prev.items():
            if gid in gid_idx and pid in pid_idx and d[gid_idx[gid], pid_idx[pid]] <= thr:
                matched[gid_idx[gid]] = pid_idx[pid]
        free_g = [i for i in range(len(g)) if i not in matched]
        free_p = [j for j in range(len(p)) if j not in matched.values()]
        if free_g and free_p:
            sub = d[np.ix_(free_g, free_p)]
            cost = np.where(sub <= thr, sub, BIG)
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < BIG:
                    matched[free_g[a]] = free_p[b]
        prev = {}
        for i, j in matched.items():
            gid, pid = g[i][0], p[j][0]
            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            last_match[gid] = pid
            prev[gid] = pid
        tp += len(matched)
        fp += len(p) - len(matched)
        fn += len(g) - len(matched)
        for i, gg in enumerate(g):
            if gg[3]:
                clicks += 1
                clicks_found += int(len(p) > 0 and d[i].min() <= thr)
    # IDF1: one-to-one gt-id <-> pred-id assignment maximising frames matched together
    idtp = 0
    if pair_counts:
        gids = sorted(gt_count)
        pids = sorted(pr_count)
        gi = {k: i for i, k in enumerate(gids)}
        pi = {k: i for i, k in enumerate(pids)}
        m = np.zeros((len(gids), len(pids)))
        for (a, b), c in pair_counts.items():
            m[gi[a], pi[b]] = c
        r, c = linear_sum_assignment(-m)
        idtp = int(m[r, c].sum())
    return {"gt": n_gt, "pred": n_pr, "tp": tp, "fp": fp, "fn": fn, "idsw": idsw,
            "idtp": idtp, "clicks": clicks, "clicks_found": clicks_found,
            "gt_ids": len(gt_count), "pred_ids": len(pr_count)}


def click_hits(gt_frames: dict, pr_frames: dict, processed: list[int], thr: float) -> tuple[int, int]:
    """Clicked points found by a prediction at the NEAREST tracked frame.

    Clicks fall every 20 frames but tracking may run on every 5th frame with a different offset, so a
    click is checked at the closest processed frame (slugs move < 1 px/frame, so a few frames don't matter).
    """
    if not processed:
        return 0, 0
    first, step = processed[0], (processed[1] - processed[0]) if len(processed) > 1 else 1
    last = processed[-1]
    n = found = 0
    for f, pts in gt_frames.items():
        fp = min(max(first + round((f - first) / step) * step, first), last)
        for _, x, y, clicked in pts:
            if not clicked:
                continue
            n += 1
            found += any((x - px) ** 2 + (y - py) ** 2 <= thr ** 2 for _, px, py in pr_frames.get(fp, ()))
    return n, found


def summarise(c: dict) -> dict:
    nan = float("nan")  # "not applicable": e.g. no labelled slug in the scored frames
    ratio = lambda num, den: round(num / den, 4) if den else nan
    return {
        "MOTA": ratio(c["gt"] - c["fn"] - c["fp"] - c["idsw"], c["gt"]),
        "IDF1": ratio(2 * c["idtp"], c["gt"] + c["pred"]),
        # ID recall: share of labelled slug positions covered by the right single track ID. Not hurt by
        # detections of slugs the annotator never clicked, so it is the fairest number on incomplete labels.
        "IDR": ratio(c["idtp"], c["gt"]),
        "precision": ratio(c["tp"], c["pred"]),
        "recall": ratio(c["tp"], c["gt"]),
        "click_recall": ratio(c["clicks_found"], c["clicks"]),
        "id_switches": c["idsw"],
        **{k: c[k] for k in ("gt", "pred", "fp", "fn", "gt_ids", "pred_ids")},
        # v2: predictions ignored in unlabelled zones, and detections on frames with no labels
        # (not scored as errors, but a high rate there means false alarms)
        "ignored_in_zones": c.get("ignored_in_zones", 0),
        "unlabelled_frames": c.get("unlabelled_frames", 0),
        "preds_per_unlabelled_frame": round(c.get("preds_on_unlabelled_frames", 0) / max(c.get("unlabelled_frames", 0), 1), 3),
    }


def filter_zones(gt_frames: dict, pr_frames: dict, zones: list[dict], cam: int, frames, thr: float):
    """Drop predictions inside an active unlabelled zone, unless a labelled slug is right there."""
    out, dropped = {}, 0
    for f in frames:
        p = pr_frames.get(f, [])
        az = active_zones(zones, cam, f) if zones else []
        if not az or not p:
            out[f] = p
            continue
        g = gt_frames.get(f, [])
        keep = []
        for pid, x, y in p:
            in_zone = any((x - z["x"]) ** 2 + (y - z["y"]) ** 2 <= z["r"] ** 2 for z in az)
            near_gt = any((x - gx) ** 2 + (y - gy) ** 2 <= thr ** 2 for _, gx, gy, _ in g)
            if in_zone and not near_gt:
                dropped += 1
            else:
                keep.append((pid, x, y))
        out[f] = keep
    return out, dropped


def evaluate(work: Path, pred_dir: Path, dist: float | None = None, all_frames: bool = False,
             quiet: bool = False, ignore_zones: bool = True, save: bool = True,
             track_filter: dict | None = None, added_labels: bool = False) -> dict:
    """Score the tracks in pred_dir against the ground truth in <work>/gt.

    added_labels: also count the slugs a reviewer confirmed (gt/<day>_added.csv, see review.py) as ground
    truth. They only sit on frames that were already labelled, so the scored frames stay the same.

    pred_dir may come from another run (e.g. v1's tracks): it is scored against THIS work
    folder's ground truth, so two pipelines can be compared on identical labels.
    """
    work, pred_dir = Path(work), Path(pred_dir)
    dist = dist or get_profile(load_json(work / "meta.json", {}).get("profile") or "tritonia_tif")["match_dist"]
    run = load_json(pred_dir / "run.json")
    if run is None:
        raise SystemExit(f"{pred_dir}/run.json missing: run track.py first")
    step = run["frame_step"]
    rows, total = [], defaultdict(int)
    for day, info in run["days"].items():
        gt = load_gt(work / "gt" / f"{safe(day)}.csv")
        if added_labels:
            merge_added(gt, work / "gt" / f"{safe(day)}_added.csv")
        pr = load_pred(pred_dir / f"{safe(day)}.csv", track_filter)
        zones = (load_json(work / "gt" / f"{safe(day)}_zones.json", {}) or {}).get("zones", []) if ignore_zones else []
        processed = list(range(1, info["frames"] + 1, step))
        for cam in info.get("cams", range(N_CAMS)):
            labelled = [f for f in processed if f in gt[cam]]
            frames = processed if all_frames else labelled
            if not frames:
                continue
            prf, dropped = filter_zones(gt[cam], pr[cam], zones, cam, processed, dist)
            c = score_sequence(gt[cam], prf, frames, dist)
            c["clicks"], c["clicks_found"] = click_hits(gt[cam], prf, processed, dist)
            unl = [f for f in processed if f not in gt[cam]]
            c["ignored_in_zones"] = dropped
            c["unlabelled_frames"] = len(unl)
            c["preds_on_unlabelled_frames"] = sum(len(prf.get(f, [])) for f in unl)
            for k, v in c.items():
                total[k] += v
            rows.append({"day": day, "cam": cam, "frames": len(frames), **summarise(c)})
    overall = summarise(total)
    if save:
        with open(pred_dir / "metrics_per_camera.csv", "w", newline="") as fh:
            if rows:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        result = {"dist_px": dist, "scored_frames": "all" if all_frames else "labelled only",
                  "ignore_zones": ignore_zones, "gt_from": str(work), "track_filter": track_filter,
                  "run": {k: v for k, v in run.items() if k != "days"}, "overall": overall}
        save_json(pred_dir / "metrics.json", result)
    if not quiet:
        for k, v in overall.items():
            print(f"{k:>26}: {v}")
        if save:
            print(f"Per-camera table: {pred_dir / 'metrics_per_camera.csv'}")
    return overall


FILTER_GRID = {"min_len": [1, 3, 6, 12, 24], "max_speed": [None, 6.0, 3.0, 1.5], "min_conf": [0.0, 0.2, 0.3, 0.4]}


def tune_track_filter(work: Path, pred_dir: Path, dist: float | None = None, grid: dict | None = None,
                      quiet: bool = False) -> tuple[dict | None, list[dict]]:
    """Grid-search the track filter on a VALIDATION tracking run, by IDF1 (ties: higher MOTA).

    Returns (best filter, or None if no filter beats the raw tracks; table of all tried).
    Use the chosen filter unchanged on the test split.
    """
    import itertools
    grid = grid or FILTER_GRID
    table = []
    raw = evaluate(work, pred_dir, dist, quiet=True, save=False)
    table.append({"filter": None, **{k: raw[k] for k in ("IDF1", "MOTA", "precision", "recall")}})
    for vals in itertools.product(*grid.values()):
        flt = dict(zip(grid, vals))
        m = evaluate(work, pred_dir, dist, quiet=True, save=False, track_filter=flt)
        table.append({"filter": flt, **{k: m[k] for k in ("IDF1", "MOTA", "precision", "recall")}})
    score = lambda r: (r["IDF1"] if r["IDF1"] == r["IDF1"] else -1, r["MOTA"] if r["MOTA"] == r["MOTA"] else -9)
    best = max(table, key=score)
    if not quiet:
        print(f"raw tracks:      IDF1 {raw['IDF1']}  MOTA {raw['MOTA']}  precision {raw['precision']}  recall {raw['recall']}")
        print(f"best filter:     {best['filter']}")
        print(f"   -> IDF1 {best['IDF1']}  MOTA {best['MOTA']}  precision {best['precision']}  recall {best['recall']}")
    return best["filter"], table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path, help="folder track.py wrote")
    ap.add_argument("--dist", type=float, help="match radius in camera pixels (default: the profile's)")
    ap.add_argument("--all-frames", action="store_true", help="also score frames with no labels")
    ap.add_argument("--no-zones", dest="ignore_zones", action="store_false",
                    help="count detections in unlabelled zones as false positives (v1 behaviour)")
    a = ap.parse_args()
    evaluate(a.work, a.pred, a.dist, a.all_frames, ignore_zones=a.ignore_zones)


if __name__ == "__main__":
    main()
