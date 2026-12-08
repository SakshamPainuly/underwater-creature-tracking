"""Build Tritonia_Track_Unlabelled.ipynb: the Kaggle notebook that runs the chosen model on the unlabelled videos.

    python tritonia/build_infer_notebook.py

Attach on Kaggle: the video dataset + the output of the run whose model to use (default: the first self-trained
student, e.g. "Sea slug selftrain test"). GPU T4. To continue a cut-off run, attach this notebook's own earlier
output as well: finished videos are copied over and skipped.
"""
from __future__ import annotations

import json

from build_notebook import HERE, code, library_code, md, pipeline_version

MODULES = ["common.py", "track.py", "infer.py"]
OUT = HERE / "Tritonia_Track_Unlabelled.ipynb"

INTRO = """
# Sea slug tracking on the unlabelled videos

Runs the best model so far (the first self-trained student) on every video that has **no** `.mdf` labels, with the
same detector settings and distance tracker that were scored in RESULTS.md (val IDF1 0.60, precision 0.83, recall
0.78 on corrected labels).

**Run:** attach the video dataset and the output of the self-training run (Add Input), Accelerator **GPU T4**,
Save & Run All. About 4-5 min per video.
**Output** (`tritonia_work_infer/`): `summary.csv` (one row per video), `timeline.csv` (slugs visible per 10 min),
`timeline.png`, `previews/*.jpg` (one frame per video with the tracks boxed) and `tracks/*.csv` (every track point).

**Reading the numbers:** a *track* is not a slug, because one slug often gets several track ids. *Slugs visible*
counts the distinct places with a track on a frame (two tracks on one slug count once), so it does not depend on ids. It is the better estimate of how many slugs are in view.

**How far to trust the counts:** on the 8 labelled validation videos (labels plus the review's added slugs), this
count correlates 0.86 with the labelled count per frame. It averages 3.5 slugs in view against 3.8 labelled (about 8% under), and
it is within one slug on 74% of frames. It undercounts the busiest scenes and overcounts some cluttered ones.
"""

SETTINGS = '''
# ---- Settings ----
from pathlib import Path
DATA_DIR = "auto"          # "auto" = the attached dataset with the .mdf files (the unlabelled videos sit beside them)
WEIGHTS = "auto"           # "auto" = runs/slug_yolo11s_self/weights/best.pt from an attached self-training output
VIDEOS = None              # None = every video without a .mdf; or a list of names, e.g. ["DEP_20240801_OHT_01_C2"]
MAX_HOURS = 10.5           # stop starting new videos after this long (Kaggle sessions end at 12 h)
DEVICE = "0"
'''

SETUP = '''
# ---- Install what the Kaggle image lacks (same versions as the training runs; needs Internet ON) ----
import importlib.util, subprocess, sys
need = {"ultralytics": "ultralytics==8.4.155", "lap": "lap>=0.5.12"}
missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
import torch
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    DEVICE = "cpu"
    print("WARNING: no GPU visible (right panel -> Accelerator -> GPU T4). Running on CPU: very slow.")
'''

PATHS = '''
# ---- Find the videos, the model and any earlier output ----
import os, shutil, time
KAGGLE_INPUT = Path(os.environ.get("TRITONIA_KAGGLE_INPUT", "/kaggle/input"))
KAGGLE_WORKING = Path(os.environ.get("TRITONIA_KAGGLE_WORKING", "/kaggle/working"))
DATA = find_data_root(KAGGLE_INPUT) if DATA_DIR == "auto" else Path(DATA_DIR)
OUT_DIR = KAGGLE_WORKING / "tritonia_work_infer"   # "tritonia_work*" so later runs never mistake it for data

if WEIGHTS == "auto":
    found = sorted(KAGGLE_INPUT.rglob("runs/slug_yolo11s_self/weights/best.pt"))
    assert found, "No self-trained model found: attach the self-training run's output (Add Input -> Your Work)"
    WEIGHTS = found[0]
WEIGHTS = Path(WEIGHTS)
print("Videos:", DATA)
print("Model:", WEIGHTS, file_sha(WEIGHTS))

earlier = sorted(p.parent for p in KAGGLE_INPUT.rglob("tritonia_work_infer/tracks/run.json"))
if earlier and not (OUT_DIR / "tracks" / "run.json").exists():
    shutil.copytree(earlier[0].parent, OUT_DIR, dirs_exist_ok=True)
    print("Continuing from", earlier[0].parent)
todo = unlabelled_videos(DATA, VIDEOS)
print(f"{len(todo)} unlabelled videos:", ", ".join(d.day for d in todo))
'''

RUN = '''
# ---- Track every unlabelled video, then summarise ----
t0 = time.time()
result = run_inference(DATA, WEIGHTS, OUT_DIR, videos=VIDEOS, device=DEVICE, max_hours=MAX_HOURS)
print(f"Done in {(time.time() - t0) / 3600:.2f} h: {result['done']} of {result['videos']} videos")
'''

REPORT = '''
# ---- Summary table and timeline plot ----
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
rows = list(csv.DictReader(open(OUT_DIR / "summary.csv"))) if (OUT_DIR / "summary.csv").exists() else []
cols = ["video", "hours", "tracks_1min", "tracks_10min", "slugs_visible_mean", "slugs_visible_max", "frames_with_slug"]
print("  ".join(f"{c:>18}" for c in cols))
for r in rows:
    print("  ".join(f"{r[c]:>18}" for c in cols))
tl = defaultdict(list)
for r in csv.DictReader(open(OUT_DIR / "timeline.csv")) if (OUT_DIR / "timeline.csv").exists() else []:
    tl[r["video"]].append((int(r["minute"]) / 60, float(r["slugs_visible"])))
if tl:
    fig, axes = plt.subplots(len(tl), 1, figsize=(10, 1.4 * len(tl)), sharex=True, squeeze=False)
    for ax, (v, pts) in zip(axes[:, 0], sorted(tl.items())):
        ax.fill_between([p[0] for p in pts], [p[1] for p in pts], step="post", alpha=0.6)
        ax.set_ylabel(v.replace("DEP_", ""), rotation=0, ha="right", fontsize=7)
        ax.set_ylim(bottom=0)
    axes[-1, 0].set_xlabel("hours into the video")
    fig.suptitle("Slugs visible (mean per 10 min), tracks lasting at least 1 min")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "timeline.png", dpi=110)
    print("Saved", OUT_DIR / "timeline.png")
done = result["done"] == result["videos"]
print("ALL STEPS DONE." if done else "NOT FINISHED: run again with this output attached to continue.")
'''


def build():
    version = pipeline_version()
    cells = [md(INTRO), code(SETTINGS), code(SETUP), md("### Library code\nHidden; nothing to edit."),
             code(f'PIPELINE_VERSION = "{version}"\n', hidden=True)]
    cells += [code(library_code(HERE / m), hidden=True) for m in MODULES]
    cells += [md("## Run"), code(PATHS), md("### Track"), code(RUN), md("### Summary"), code(REPORT)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {OUT} ({len(cells)} cells, {version})")


if __name__ == "__main__":
    build()
