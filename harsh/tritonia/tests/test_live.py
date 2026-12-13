"""Live tracker (tritonia/live) on a generated video with a stand-in detector. CPU, no model needed.

    python tritonia/tests/test_live.py      (or: pytest tritonia/tests/test_live.py)
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "live"))

from app import clean, create_app, start_engine  # noqa: E402
from engine import Engine, load_labels, match_labels  # noqa: E402

W, H, N = 640, 360, 40


def make_clip(folder: Path) -> str:
    """A dark clip with one bright 'slug' moving 2 px per frame, plus a labels file that clicks it."""
    name = "DEP_20240101_OHT_01_B1_f100.mp4"
    out = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    rows = ["clip_frame,x,y"]
    for i in range(N):
        img = np.full((H, W, 3), 30, np.uint8)
        x, y = 100 + 2 * i, 180
        cv2.circle(img, (x, y), 12, (230, 230, 230), -1)
        out.write(img)
        rows.append(f"{i},{x},{y}")
    out.release()
    (folder / name).with_suffix(".labels.csv").write_text("\n".join(rows))
    return name


def bright_blob_detector(img, conf, imgsz):
    """Stand-in for YOLO: one box around the brightest pixel."""
    y, x = np.unravel_index(np.argmax(img[:, :, 0]), img.shape[:2])
    return np.array([[x - 15, y - 15, x + 15, y + 15, 0.9]])


def wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_match_labels_is_one_to_one():
    assert match_labels([(0, 0), (5, 0)], [(1, 0)]) == [True, False]
    assert match_labels([(0, 0)], [(100, 0)]) == [False]
    assert match_labels([], [(1, 1)]) == []


def test_clean_rejects_bad_settings():
    assert clean({"conf": 0.3, "show_ids": 0}, ["a.mp4"]) == {"conf": 0.3, "show_ids": False}
    for bad in ({"conf": 5}, {"video": "../secret.mp4"}, {"device": "cuda"}, {"frame_step": 0}):
        try:
            clean(bad, ["a.mp4"])
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_engine_tracks_one_slug_and_finds_its_clicks():
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        name = make_clip(folder)
        assert len(load_labels(folder / name.replace(".mp4", ".labels.csv"))) == N
        eng = Engine(folder / "none.pt", folder, device="cpu", detector=bright_blob_detector)
        threading.Thread(target=eng.run, daemon=True).start()
        try:
            assert wait_for(lambda: eng.latest_jpeg), "first frame never drawn"
            eng.update(frame_step=1, max_fps=60)  # settings apply from the next frame; tracks are kept
            eng.seek(0)
            assert wait_for(lambda: eng.stats.frame == 0 and eng.tracker_step == 1)
            eng.update(playing=True)
            assert wait_for(lambda: not eng.settings.playing and eng.stats.frame >= N - 2), eng.stats
            st = eng.stats
            assert st.tracks_total == 1, st          # one slug, one identity all the way
            assert st.on_screen == 1
            assert st.labelled_total >= N - 3
            assert st.found_total / st.labelled_total > 0.9
            client = create_app(eng).test_client()
            assert client.get("/api/state").get_json()["stats"]["tracks_total"] == 1
            assert client.post("/api/control", json={"conf": 9}).status_code == 400
            assert client.post("/api/seek", json={"frame": 0}).status_code == 200
            assert wait_for(lambda: eng.stats.frame == 0 and eng.stats.tracks_total <= 1)
            eng.seek(20)  # warm-up: the slug is already confirmed on the first frame shown after a jump
            assert wait_for(lambda: eng.stats.frame == 20 and eng.stats.on_screen == 1), eng.stats
        finally:
            eng.stop()



def test_pick_device_prefers_cuda_then_mps():
    import types
    from unittest import mock

    def fake_torch(cuda: bool, mps: bool):
        return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda),
                                     backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))
    for cuda, mps, want in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
        with mock.patch.dict(sys.modules, {"torch": fake_torch(cuda, mps)}):
            assert Engine._pick_device() == want, (cuda, mps)


def test_detector_tab_opens_with_and_without_the_bundle():
    from detector_api import DETECTOR_ROOT, detector_root

    fresh_clone = detector_root(HERE / "no-such-bundle")  # the exported bundle is not in git
    assert (fresh_clone / "src" / "detect" / "__init__.py").is_file(), fresh_clone
    assert (fresh_clone / "configs" / "gui_species.json").is_file(), fresh_clone
    with tempfile.TemporaryDirectory() as d:
        bundle = Path(d)
        (bundle / "src" / "detect").mkdir(parents=True)
        assert detector_root(bundle) == bundle
        eng = Engine(bundle / "none.pt", bundle, device="cpu", detector=bright_blob_detector)
        reply = create_app(eng).test_client().get("/api/detector/config")
    assert reply.status_code == 200, reply.get_json()
    assert reply.get_json()["key"] == "lobster"
    assert Path(reply.get_json()["weights_dir"]) == DETECTOR_ROOT / "weights"


def test_page_opens_without_the_slug_model():
    with tempfile.TemporaryDirectory() as d:
        eng = Engine(Path(d) / "none.pt", Path(d), device="cpu")  # a fresh clone has no slug model
        assert start_engine(eng) is False
        client = create_app(eng).test_client()
        page = client.get("/")
        assert page.status_code == 200
        page.close()
        assert "Image detector" in client.get("/api/state").get_json()["stats"]["error"]


if __name__ == "__main__":
    for fn in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        fn()
        print("ok", fn.__name__)
