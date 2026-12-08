"""End-to-end test of review.py on fake videos (CPU, no model needed).

    python tritonia/tests/test_review.py      (or: pytest tritonia/tests/test_review.py)

Setup: fake Hermissenda-style videos; "model" tracks are made from the labels themselves. Then one labelled
slug is deleted from the labels (a slug the annotator "missed") and a track on empty rock is added
(a real false alarm). The review must offer both, cut thumbnails from the video, write the page, and after
the decisions (missed slug = slug, rock = not) the corrected labels must turn the missed slug into hits.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from common import find_days, get_profile, safe, save_json  # noqa: E402
from evaluate import evaluate  # noqa: E402
from make_synthetic import make_video_day  # noqa: E402
from prepare import day_gt, write_gt  # noqa: E402
from review import load_decisions, run_apply, run_build  # noqa: E402

FRAMES, STEP = 160, 5
NAMES = ["DEP_20240620_OHT_01_C5", "DEP_20240626_OHT_02_B4"]


def make_tracks(gt_rows: list[dict], out_csv: Path, extra: list[tuple]):
    """Every labelled slug becomes one predicted track (every STEP-th frame), plus `extra` detections."""
    rows = []
    for r in gt_rows:
        if (r["frame"] - 1) % STEP == 0:
            rows.append((r["cam"], r["frame"], r["gt_id"] + 1, r["x"], r["y"], 0.8))
    rows += extra
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cam", "frame", "track_id", "x1", "y1", "x2", "y2", "conf"])
        for cam, f, tid, x, y, c in sorted(rows, key=lambda r: (r[1], r[2])):
            w.writerow([cam, f, tid, f"{x - 30:.1f}", f"{y - 30:.1f}", f"{x + 30:.1f}", f"{y + 30:.1f}", c])


def build_fixture(tmp: Path):
    data, src = tmp / "raw", tmp / "src"
    data.mkdir()
    (src / "gt").mkdir(parents=True)
    prof = get_profile("hermissenda_mp4")
    for i, name in enumerate(NAMES):
        make_video_day(data / f"{name}.mp4", FRAMES, seed=10 + i)
    days = {d.day: d for d in find_days(data)}
    tracks = src / "tracks" / "model_val"
    tracks.mkdir(parents=True)
    run = {"frame_step": STEP, "days": {}}
    missed = None
    for name in NAMES:
        rows = day_gt(days[name].media, days[name].mdf, prof, "v2")[0]
        ids = sorted({r["gt_id"] for r in rows})
        rock = [(0, f, 999, 480.0, 40.0, 0.6) for f in range(1, FRAMES + 1, STEP)]  # top centre: empty rock
        make_tracks(rows, tracks / f"{safe(name)}.csv", rock)
        if missed is None:  # the annotator "missed" this slug: drop it from the labels
            missed = (name, ids[0])
            rows = [r for r in rows if r["gt_id"] != ids[0]]
        write_gt(src / "gt" / f"{safe(name)}.csv", rows)
        run["days"][name] = {"frames": FRAMES, "cams": [0]}
    save_json(tracks / "run.json", run)
    save_json(src / "splits.json", {n: "val" for n in NAMES})
    save_json(src / "meta.json", {"profile": "hermissenda_mp4"})
    return data, src, tracks, missed


def test_review_end_to_end():
    with tempfile.TemporaryDirectory(prefix="review_test_") as t:
        tmp = Path(t)
        data, src, tracks, missed = build_fixture(tmp)
        work = tmp / "review"
        summary = run_build(work, data, src, {"model_val": tracks}, pages=("val",), min_fp=5, quiet=True)
        items = json.loads((work / "review_items.json").read_text())["items"]
        assert summary["thumbs"]["done"] == len(items) and not summary["thumbs"]["missing_videos"]
        page = (work / "review_val.html").read_text()
        assert page.count('class="item"') == len(items) and "data:image/jpeg;base64," in page

        by_src = defaultdict(list)
        for it in items:
            by_src[(it["day"], it["sources"][0])].append(it)
        miss_item = by_src[(missed[0], f"model_val:{missed[1] + 1}")]
        rock_items = [it for it in items if any(s.endswith(":999") for s in it["sources"])]
        assert len(miss_item) == 1, f"missed slug not offered: {[i['sources'] for i in items]}"
        assert len(rock_items) == len(NAMES), "the rock track should be offered once per video"

        decisions = {miss_item[0]["id"]: "slug", **{it["id"]: "not" for it in rock_items}}
        dpath = tmp / "review_decisions_val.json"
        dpath.write_text(json.dumps({"page": "val", "decisions": decisions}))
        assert load_decisions([dpath]) == decisions

        report = run_apply(work, [dpath], quiet=True)
        assert report["added"][missed[0]]["slugs"] == 1 and report["added"][missed[0]]["points"] > 0
        before = evaluate(work, work / "tracks" / "model_val", quiet=True, save=False)
        after = evaluate(work, work / "tracks" / "model_val", quiet=True, save=False, added_labels=True)
        assert after["precision"] > before["precision"], (before, after)
        assert after["click_recall"] == before["click_recall"], "added points must never count as clicks"
        rows = {(s["tracks"], s["labels"]): s for s in report["scores"]}
        assert rows[("model_val", "corrected")]["precision"] == after["precision"]
        print(f"OK: {len(items)} items; precision {before['precision']:.3f} -> {after['precision']:.3f} "
              f"with the confirmed slug; IDR {before['IDR']:.3f} -> {after['IDR']:.3f}")


def test_follow_up_round():
    """A new model is reviewed later: earlier ids and decisions stay, only its new tracks are offered."""
    with tempfile.TemporaryDirectory(prefix="review_round2_") as t:
        tmp = Path(t)
        data, src, tracks, missed = build_fixture(tmp)
        first = tmp / "review"
        run_build(first, data, src, {"model_val": tracks}, pages=("val",), min_fp=5, quiet=True)
        old = json.loads((first / "review_items.json").read_text())["items"]
        miss = next(it for it in old if it["day"] == missed[0] and it["sources"][0] == f"model_val:{missed[1] + 1}")
        d1 = tmp / "review_decisions_val.json"
        d1.write_text(json.dumps({"decisions": {it["id"]: ("slug" if it is miss else "not") for it in old}}))

        # the new model: same tracks (so the missed slug and the rock again) plus a new object on the far left
        new_dir = tmp / "src" / "tracks" / "model2_val"
        shutil.copytree(tracks, new_dir)
        for name in NAMES:
            extra = [(0, f, 777, 60.0, 300.0, 0.7) for f in range(1, FRAMES + 1, STEP)]
            path = new_dir / f"{safe(name)}.csv"
            with open(path, "a", newline="") as fh:
                w = csv.writer(fh)
                for cam, f, tid, x, y, c in extra:
                    w.writerow([cam, f, tid, x - 30, y - 30, x + 30, y + 30, c])
        second = tmp / "review2"
        summary = run_build(second, data, first, {"model2_val": new_dir}, pages=("val",), min_fp=5, quiet=True,
                            previous=first)
        meta = json.loads((second / "review_items.json").read_text())
        new = [it for it in meta["items"] if it["id"].startswith("fa2:")]
        assert [it["id"] for it in meta["items"][:len(old)]] == [it["id"] for it in old], "earlier ids changed"
        assert len(new) == len(NAMES) and all(any(s.endswith(":777") for s in it["sources"]) for it in new), \
            [it["sources"] for it in new]
        assert set(summary["pages"]) == {"val2"} and (second / "review_val2.html").exists()
        assert (second / "tracks" / "model_val" / "run.json").exists(), "earlier model not kept for rescoring"

        d2 = tmp / "review_decisions_val2.json"
        d2.write_text(json.dumps({"decisions": {it["id"]: "slug" for it in new}}))
        report = run_apply(second, [d1, d2], quiet=True)
        assert not report["unknown_ids"]
        assert sum(a["slugs"] for a in report["added"].values()) == 1 + len(NAMES)
        rows = {(s["tracks"], s["labels"]): s for s in report["scores"]}
        assert rows[("model2_val", "corrected")]["precision"] > rows[("model_val", "corrected")]["precision"] - 1e-9
        print(f"OK: round 2 offered {len(new)} new items, kept {len(old)} earlier ids")


def test_filter_pseudo():
    """Only "slug" pseudo tracks stay; unreviewed ones stay unless asked otherwise."""
    from review import filter_pseudo
    with tempfile.TemporaryDirectory(prefix="review_pseudo_") as t:
        gt = Path(t)
        rows = [{"cam": 0, "frame": f, "gt_id": gid, "x": 10.0, "y": 10.0, "clicked": 0, "track": -1}
                for gid in (1000001, 1000002, 1000003) for f in range(1, 6)]
        write_gt(gt / "VID_pseudo.csv", rows)
        dec = {"ps:VID:0:1000001": "slug", "ps:VID:0:1000002": "not"}
        out = filter_pseudo(gt, dec)
        kept = {int(r["gt_id"]) for r in csv.DictReader(open(gt / "VID_pseudo.csv"))}
        assert kept == {1000001, 1000003} and out == {"kept_reviewed": 1, "dropped": 1, "unreviewed": 1,
                                                       "keep_unreviewed": True}, (kept, out)
        filter_pseudo(gt, dec, keep_unreviewed=False)
        kept = {int(r["gt_id"]) for r in csv.DictReader(open(gt / "VID_pseudo.csv"))}
        assert kept == {1000001}, kept
        print("OK: pseudo filter")


if __name__ == "__main__":
    test_review_end_to_end()
    test_follow_up_round()
    test_filter_pseudo()
