"""infer.py on fake videos (CPU). Needs a small model trained on the fake videos:

    TRITONIA_TEST_WEIGHTS=.../_test/runs/test/weights/best.pt python tritonia/tests/test_infer.py

(the smoke test / notebook test mode makes one). Without it, only the summary maths is tested.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infer import count_distinct, read_tracks, run_inference, summarise_video, unlabelled_videos  # noqa: E402
from make_synthetic import make_video_day  # noqa: E402

FRAMES = 300


def test_summarise_video():
    # two tracks: one 2 min long (kept), one 20 s (dropped); frame step 5, 1 s per frame
    tracks = {1: [(f, 100.0 + f, 50.0, 0.8, 0, 0, 0, 0) for f in range(1, 122, 5)],
              2: [(f, 300.0, 300.0, 0.5, 0, 0, 0, 0) for f in range(1, 22, 5)]}
    row, timeline = summarise_video(tracks, n_frames=600, frame_step=5, spf=1)
    assert row["tracks_all"] == 2 and row["tracks_1min"] == 1 and row["tracks_10min"] == 0, row
    assert row["slugs_visible_max"] == 1 and abs(row["slugs_visible_mean"] - 25 / 120) < 0.01, row
    assert row["median_speed_px_per_min"] == 60.0 and row["median_track_min"] == 2.0, row
    assert timeline[0]["minute"] == 0 and len(timeline) == 1, timeline
    # a second track sitting on the first one (2 px away) is the same slug: still 1 visible
    tracks[3] = [(f, x + 2, y, c, 0, 0, 0, 0) for f, x, y, c, *_ in tracks[1]]
    row2, _ = summarise_video(tracks, n_frames=600, frame_step=5, spf=1, dedup_px=30)
    assert row2["tracks_1min"] == 2 and row2["slugs_visible_max"] == 1, row2
    assert row2["slugs_visible_mean"] == row["slugs_visible_mean"], row2
    print("OK: summary maths")


def test_count_distinct():
    assert count_distinct([], 30) == 0
    assert count_distinct([(0, 0), (10, 0), (100, 0)], 30) == 2
    print("OK: count_distinct")


def test_run_inference():
    weights = os.environ.get("TRITONIA_TEST_WEIGHTS")
    if not weights or not Path(weights).exists():
        print("SKIP: set TRITONIA_TEST_WEIGHTS to a model trained on the fake videos")
        return
    with tempfile.TemporaryDirectory(prefix="infer_test_") as t:
        data, out = Path(t) / "raw", Path(t) / "out"
        data.mkdir()
        make_video_day(data / "DEP_20240801_OHT_01_C2.mp4", FRAMES, seed=3)
        make_video_day(data / "DEP_20240801_OHT_02_B4.mp4", FRAMES, seed=4)
        name = "DEP_20240801_OHT_02_B4"  # its labels are removed; OHT_01_C2 stays labelled and must be skipped
        (data / f"{name}.mp4.mdf").unlink()
        (data / f"{name}_PT.csv").unlink()
        assert [d.day for d in unlabelled_videos(data)] == [name], unlabelled_videos(data)
        res = run_inference(data, weights, out, device="cpu", quiet=True)
        assert res["done"] == 1 and res["summary"][0]["video"] == name, res
        row = res["summary"][0]
        assert row["tracks_1min"] >= 1 and row["slugs_visible_mean"] > 0, row
        assert (out / "previews" / f"{name}.jpg").exists() and (out / "timeline.csv").exists()
        assert read_tracks(out / "tracks" / f"{name}.csv")
        run = json.loads((out / "tracks" / "run.json").read_text())
        mtime = (out / "tracks" / f"{name}.csv").stat().st_mtime
        run_inference(data, weights, out, device="cpu", quiet=True)  # second run: nothing re-tracked
        assert (out / "tracks" / f"{name}.csv").stat().st_mtime == mtime
        assert json.loads((out / "tracks" / "run.json").read_text())["days"] == run["days"]
        with open(out / "summary.csv") as fh:
            assert len(list(csv.DictReader(fh))) == 1
        print(f"OK: {name}: {row}")


if __name__ == "__main__":
    test_summarise_video()
    test_count_distinct()
    test_run_inference()
