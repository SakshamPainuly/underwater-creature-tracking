"""Build Tritonia_Label_Review.ipynb: the Kaggle notebook that makes the label review pages (CPU only).

    python tritonia/build_review_notebook.py

Attach on Kaggle: the video dataset + the outputs of the runs whose tracks should be reviewed (e.g.
"Sea slug v2 test" and "Sea slug selftrain test"). No GPU needed. Download the review_*.html pages from
the output, review them in a browser, then run `review.py apply` (or the self-training notebook with
REVIEW_DECISIONS set) with the downloaded decision files.
"""
from __future__ import annotations

import json
from pathlib import Path

from build_notebook import HERE, code, library_code, md, pipeline_version

MODULES = ["common.py", "evaluate.py", "review_page.py", "review.py"]
OUT = HERE / "Tritonia_Label_Review.ipynb"

INTRO = """
# Sea slug label review: build the review pages

Every visible slug was meant to be clicked, but some were missed. This notebook finds them so a person can confirm them:

* **val / test pages:** tracks the models found where no slug is labelled (merged across models, biggest first).
  Confirmed slugs become extra labels, so every model can be rescored fairly on corrected labels.
* **train page:** the self-training pseudo-label tracks. Only the ones marked *Slug* are kept for the next training run.

**Run:** attach the video dataset and the run outputs (Add Input), Accelerator **None** (CPU is enough), Save & Run All.
**Then:** download `slug_review/review_val.html` (and test, train) from the Output tab, open each in a browser,
press **Y / N / U** per item, and click **Download decisions**. Items are sorted by how much they affect the scores,
so stopping part-way still helps most.
"""

SETTINGS = '''
# ---- Settings ----
from pathlib import Path
DATA_DIR = "auto"          # "auto" = the attached dataset with the .mdf files
PAGES = ["val", "test", "train"]   # train = pseudo-label review
MIN_FP = 12                # a track needs this many unmatched detections on labelled frames (12 x 5 s = 1 min)
PREVIOUS = "auto"          # "auto" = an attached earlier review (slug_review/review_items.json) -> follow-up round:
                           # only models it did not cover are reviewed, earlier ids and decisions stay. None = fresh.
ROUND = 3                  # follow-up round number: new ids fa3:..., page review_val3.html
'''

PATHS = '''
# ---- Find the attached data and run outputs ----
import os, shutil, time, json
KAGGLE_INPUT = Path(os.environ.get("TRITONIA_KAGGLE_INPUT", "/kaggle/input"))
KAGGLE_WORKING = Path(os.environ.get("TRITONIA_KAGGLE_WORKING", "/kaggle/working"))
SCRATCH = Path(os.environ.get("TRITONIA_SCRATCH", "/tmp/slug_review_scratch"))
DATA = find_data_root(KAGGLE_INPUT) if DATA_DIR == "auto" else Path(DATA_DIR)
WORK = KAGGLE_WORKING / "slug_review"

PREV = None
if PREVIOUS == "auto":
    PREV = next((p.parent for p in sorted(KAGGLE_INPUT.rglob("slug_review/review_items.json"))), None)
elif PREVIOUS:
    PREV = Path(PREVIOUS)
done_labels = {p.name for p in (PREV / "tracks").iterdir()} if PREV else set()
if PREV:
    print("Follow-up round", ROUND, "after the review in", PREV, "| already reviewed:", sorted(done_labels))

runs = {}  # work-folder name -> path (first copy found; a later run's output usually holds both splits)
for rj in sorted(KAGGLE_INPUT.rglob("tracks/*_distance/run.json")):
    wd = rj.parents[2]
    if wd.name.startswith("tritonia_work") and wd.resolve() != WORK.resolve():
        runs.setdefault(wd.name, [])
        if wd not in runs[wd.name]:
            runs[wd.name].append(wd)
TRACKS = {}
for name, dirs in sorted(runs.items()):
    label = name.replace("tritonia_work_", "") or name
    for split in ("val", "test"):
        for wd in dirs:  # the copy that has this split
            d = wd / "tracks" / f"{split}_distance"
            if (d / "run.json").exists() and f"{label}_{split}" not in done_labels:
                TRACKS[f"{label}_{split}"] = d
                break
# labels: the self-training run's folder has the pseudo-labels too
gt_candidates = [wd for dirs in runs.values() for wd in dirs if (wd / "splits.json").exists()]
GT_FROM = PREV or next((wd for wd in gt_candidates if list((wd / "gt").glob("*_pseudo.csv"))), None) or gt_candidates[0]
print("Videos:", DATA)
print("Labels and split from:", GT_FROM)
for k, v in TRACKS.items():
    print(f"  tracks {k:<24} {v}")
assert TRACKS, "No tracks found: attach the outputs of the tracking runs (Add Input -> Your Work)"
'''

BUILD = '''
# ---- Collect the review items, cut thumbnails from the videos, write the pages ----
t0 = time.time()
pages = tuple(p for p in PAGES if p != "train") if PREV else tuple(PAGES)  # pseudo-labels were reviewed in round 1
summary = run_build(WORK, DATA, GT_FROM, TRACKS, pages=pages, min_fp=MIN_FP, thumbs_dir=SCRATCH / "thumbs",
                    previous=PREV, round_no=ROUND)
print(f"Done in {(time.time() - t0) / 60:.1f} min")
for page, path in summary["pages"].items():
    print(f"  {page:<6} {summary['items'][page.rstrip('0123456789')]:>5} items  {Path(path).stat().st_size / 1e6:6.1f} MB  {path}")
if summary["thumbs"]["missing_videos"]:
    print("WARNING: videos not found for", summary["thumbs"]["missing_videos"])
'''

BUNDLE = '''
# ---- Keep the output small: pages + what `review.py apply` needs to rescore ----
import zipfile
bundle = KAGGLE_WORKING / "slug_review_bundle.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(WORK.rglob("*")):
        if p.is_file() and p.suffix != ".html":
            z.write(p, p.relative_to(WORK.parent))
print(f"{bundle.name}: {bundle.stat().st_size / 1e6:.1f} MB (labels, tracks, review_items.json; no images)")
print("Download the review_*.html pages from slug_review/ in the Output tab.")
'''


def build():
    version = pipeline_version()
    cells = [md(INTRO), code(SETTINGS),
             md("### Library code\nHidden; nothing to edit."),
             code(f'PIPELINE_VERSION = "{version}"\n', hidden=True)]
    cells += [code(library_code(HERE / m), hidden=True) for m in MODULES]
    cells += [md("## Run"), code(PATHS), md("### Build the review pages"), code(BUILD),
              md("### Bundle"), code(BUNDLE)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {OUT} ({len(cells)} cells, {version})")


if __name__ == "__main__":
    build()
