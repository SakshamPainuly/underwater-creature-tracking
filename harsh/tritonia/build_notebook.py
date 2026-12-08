"""Build the Run-All pipeline notebooks:
  Tritonia_Slug_Tracking_v2.ipynb        YOLO11s (PIPELINE_MODE "v1" or "v2")
  Tritonia_Slug_Tracking_v2_large.ipynb  YOLO11m, compared against the YOLO11s v2 run

    python tritonia/build_notebook.py            # both
    python tritonia/build_notebook.py large      # just one

The .py modules stay the source of truth; this inlines them (minus their command-line
main()) into hidden cells, then adds a settings cell and one cell per step.
Rebuild after editing any module.

The original v1 notebook (Tritonia_Slug_Tracking.ipynb, commit 603be76) is left untouched
so the two can be compared; v2's last cell scores v1's tracks against v2's labels.
"""
from __future__ import annotations

import ast
import json
import subprocess
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ["common.py", "audit.py", "prepare.py", "train.py", "track.py", "evaluate.py", "pseudolabel.py",
           "degrade.py", "review_page.py", "review.py", "tests/make_synthetic.py"]
LOCAL = {"common", "audit", "prepare", "train", "track", "evaluate", "pseudolabel", "degrade", "review", "review_page"}


def library_code(path: Path) -> str:
    """Module source without docstring, __future__ import, local imports, main() and __main__ guard."""
    src = path.read_text()
    lines = src.splitlines()
    drop = set()
    for node in ast.parse(src).body:
        rng = range(node.lineno - 1, node.end_lineno)
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            drop.update(rng)  # module docstring
        elif isinstance(node, ast.ImportFrom) and (node.module == "__future__" or node.module in LOCAL):
            drop.update(rng)
        elif isinstance(node, ast.FunctionDef) and node.name == "main":
            drop.update(rng)
        elif isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            drop.update(rng)
    code = "\n".join(l for i, l in enumerate(lines) if i not in drop)
    while "\n\n\n\n" in code:
        code = code.replace("\n\n\n\n", "\n\n\n")
    return f"# ---- library: {path.relative_to(HERE)} (no need to edit) ----\n" + code.strip() + "\n"


def pipeline_version() -> str:
    """Git commit of the modules this notebook was built from (+dirty if uncommitted edits)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!*.ipynb"], cwd=HERE, capture_output=True,
                               text=True).stdout.strip()
        return f"v2-{sha}{'-dirty' if dirty else ''} ({date.today()})"
    except Exception:  # noqa: BLE001
        return f"v2-unknown ({date.today()})"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str, hidden: bool = False) -> dict:
    meta = {"jupyter": {"source_hidden": True}, "collapsed": False} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


INTRO = """
# Sea-slug detection + tracking (Hermissenda MP4 videos or Tritonia TIF stacks)

**How to use:** edit the **Settings** cell, then **Run → Run All Cells**.

**Data:** the professor's **Hermissenda MP4 videos** (one camera, 1920x1080, 1 frame per real second, each tracked
video with its `X.mp4.mdf`) or the older **Tritonia TIF stacks** (6-camera montage, 1 frame per 15 s). The kind is
detected from the files and every threshold (box size, gap rule, speeds, image size, tracking step) comes from a
profile measured on that data. `PIPELINE_MODE` runs either the fixed pipeline (`"v2"`) or the original behaviour
(`"v1"`) on the same data, so the two can be compared.
Every step skips finished work, so after a restart or log-out just **Run All** again
(training resumes from the last epoch).

### What changed from v1 (`Tritonia_Slug_Tracking.ipynb`)
| v1 problem | v2 fix |
|---|---|
| Tracks that start late / end early in mid-picture leave real slugs unlabelled → taught as background, scored as false positives | Those spots become **unlabelled zones**: painted grey in training crops, ignored when scoring. Audit shows `zone_*.png` previews to check |
| Changing BOX / STRIDE / MAX_GAP after training silently reused the old model | Retrains automatically when the prepared data is newer than the run (old run is kept, renamed) |
| < 3 labelled days → no val set → crash | Falls back to a **camera split** (one val camera, one test camera); clear error if even that is impossible |
| Misplaced clicks (42–76 px jumps) became wrong boxes | Outlier clicks dropped; tracks cut at impossible jumps |
| ByteTrack (box overlap) breaks when slugs move > 1 box per frame | Adds a **distance tracker**; both are run on val and the better one (by IDF1) is used from then on |
| Cached tracking / degradation results could be stale | Each result records weights + settings and is redone if they differ |
| Val numbers looked like final numbers | Val is labelled *development*; only the locked test is the result |
| False alarms on unlabelled frames were invisible | Reported as `preds_per_unlabelled_frame` |
| No record of versions | `environment.json` (package versions, GPU, notebook version) goes into the results zip |
| 16-bit flicker, open file handles, silent duplicate names | Fixed per stack / closed / reported |

### Running on Kaggle
1. **Data:** attach the Tritonia dataset (labelled days only: each TIF with its `.mdf`). It is found automatically.
2. **Settings (right panel):** Accelerator **GPU T4 x1** (or P100), **Internet ON** (installs ultralytics).
3. **Save Version → Save & Run All.** A session stops at 12 h, so the notebook works in sessions:
   training pauses after an epoch before `SESSION_HOURS`, the degradation step stops starting new levels,
   and everything finished is saved in the output.
4. **Not finished?** (the last cell says so) Create a new version, **Add Input → Notebook Output → this notebook**,
   and Save & Run All again. It copies the previous output back and carries on: no step is redone.
5. Download `tritonia_work_v2/results_bundle_v2.zip` from the output.

Big temporary files (training crops) go to `/tmp` and are rebuilt only when training still needs them;
`/kaggle/working` keeps only results, labels and weights.

### Comparing v1 and v2
1. Run this notebook with `PIPELINE_MODE = "v1"` (writes `tritonia_work_v1`).
2. Run it again with `PIPELINE_MODE = "v2"` and, on Kaggle, the v1 output attached. v2 **reuses v1's split**
   (same val/test recordings) and step 8 scores **v1's and v2's tracks against the same v2 labels**, side by side,
   with and without the unlabelled-zone rule. Keep `EPOCHS` the same in both runs.

**First time?** Set `TEST_MODE = True`: fake videos *with realistic label flaws*, ~10 min on a GPU.
"""

SETTINGS = '''
# ======================= SETTINGS: edit these, then Run All =======================
from pathlib import Path

# Which pipeline to run. "v2" = with the review fixes. "v1" = the original behaviour (every click
# kept, nothing masked, ByteTrack only), run on the SAME data/profile so the two can be compared:
# run once with "v1", then once with "v2" (attach the v1 output on Kaggle) and step 8 compares them.
PIPELINE_MODE = "v2"

# "auto" works on Kaggle and on a normal PC:
#   Kaggle: DATA = every attached dataset with .mdf files, WORK = /kaggle/working/tritonia_work_<mode>,
#           V1 = an attached v1 output (tritonia_work_v1, or the old notebook's tritonia_work), if any
#   PC:     DATA = ~/tritonia_raw, WORK = ~/tritonia_work_<mode>, V1 = ~/tritonia_work_v1
DATA_DIR = "auto"
WORK_DIR = "auto"
V1_WORK_DIR = "auto"

# OneDrive download with rclone (PC only; on Kaggle attach the data as a Kaggle dataset instead).
RCLONE_SOURCE = ""

TEST_MODE = False        # True = run everything on small fake data (with label flaws) to check the setup

# "auto" = from the data's profile (picked by file type; see the profile printout in step 1):
#   Hermissenda MP4 (1920x1080, 1 frame/s): box 60 px, every 60th labelled frame, max gap 600 frames,
#     image size 960, match radius 30 px, track every 5th frame
#   Tritonia TIF (6 x 352x240, 1 frame/15 s): box 20, stride 4, max gap 240, image size 640, radius 10
BOX = "auto"             # slug box size in pixels: check the audit previews
STRIDE = "auto"          # use every Nth labelled frame for training
MAX_GAP = "auto"         # longer click gaps are cut unless the slug was resting
IMGSZ = "auto"           # training/tracking image size
MATCH_DIST = "auto"      # a tracked slug is correct if within this many pixels of the clicked point
MASK_ZONES = True        # paint over unlabelled zones in training crops (v2 only)
MODEL = "yolo11s.pt"
EPOCHS = 100             # keep the SAME in the v1 and v2 runs for a fair comparison
BATCH = -1               # -1 = largest batch that fits on the GPU
RUN_NAME = "slug_yolo11s"
TRACKERS = ["bytetrack", "distance"]   # v2: both run on val, the better one is used later (v1: ByteTrack only)

SELF_TRAIN = False       # self-training: the baseline run's model labels the slugs the annotator missed on the
                         # TRAINING videos (pseudo-labels), then a fresh model trains on real + pseudo labels
PSEUDO_FRAME_STEP = 10   # teacher tracks every 10th frame of the training videos (pseudo-labelling speed)
REVIEW = "auto"          # label review (Tritonia_Label_Review.ipynb): attach its output + a dataset with the
                         # downloaded review_decisions_*.json. Pseudo tracks marked "not"/"unsure" are dropped, and
                         # step 8 adds "corrected labels" rows (confirmed missed slugs count as ground truth). "" = off
TRACK_FILTER = True     # tune a "slug-like track" filter on val (min length, max speed, min confidence)
                         # and report every score with and without it: removes fish / flicker tracks
RUN_DEGRADE = True
DEGRADE_MAX_FRAMES = None   # e.g. 600 for a quicker rough curve
RUN_TEST_SPLIT = False      # locked test days: set True ONCE, at the very end

# Session budget. Kaggle stops a session at 12 h. Training pauses (resumably) and the
# degradation step stops starting new levels so everything is saved before then.
# Next session: attach this notebook's output (Add Input -> Notebook output) and Run All again.
SESSION_HOURS = 11.0      # Kaggle only; ignored on a PC
RESERVE_HOURS = 1.5       # time kept after training for tracking, scoring and saving
'''

SETUP = '''
# ---- Step 0: environment, packages, GPU ----
import importlib.util, os, platform, shutil, subprocess, sys, time
SESSION_START = time.time()
KAGGLE_INPUT = Path(os.environ.get("TRITONIA_KAGGLE_INPUT", "/kaggle/input"))
KAGGLE_WORKING = Path(os.environ.get("TRITONIA_KAGGLE_WORKING", "/kaggle/working"))
ON_KAGGLE = KAGGLE_INPUT.is_dir()
# Scratch = big files that need not be saved (training crops, downloads). On Kaggle /kaggle/working
# is the saved output and is small, so crops go to /tmp and are rebuilt when needed.
SCRATCH = Path(os.environ.get("TRITONIA_SCRATCH", "/tmp/tritonia_scratch" if ON_KAGGLE else str(Path.home() / "tritonia_scratch")))
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(SCRATCH)  # ultralytics downloads yolo11s.pt etc. into the current folder
DEADLINE = SESSION_START + SESSION_HOURS * 3600 if ON_KAGGLE else None
def hours_left():
    return (DEADLINE - time.time()) / 3600 if DEADLINE else float("inf")

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

if importlib.util.find_spec("torch") is None:
    print("Installing PyTorch (one time)...")
    if platform.system() == "Windows" and shutil.which("nvidia-smi"):
        pip("torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu124")
    else:
        pip("torch", "torchvision")
need = {"ultralytics": "ultralytics==8.4.155", "tifffile": "tifffile", "lap": "lap>=0.5.12",
        "cv2": "opencv-python", "scipy": "scipy", "yaml": "pyyaml", "matplotlib": "matplotlib"}
missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("Installing", missing, "(on Kaggle this needs Settings -> Internet ON)")
    pip(*missing)

import torch
if torch.cuda.is_available():
    DEVICE = "0"
    print("GPU:", torch.cuda.get_device_name(0), f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")
else:
    DEVICE = "cpu"
    print("WARNING: no CUDA GPU visible. On Kaggle: right panel -> Accelerator -> GPU T4 x1 (or P100).")
WORKERS = 4 if platform.system() == "Windows" else 8
print("Running on", "Kaggle" if ON_KAGGLE else platform.node(),
      f"| session budget {SESSION_HOURS} h" if ON_KAGGLE else "")
'''

PATHS = '''
# ---- Where this run reads and writes; continue from an attached previous output ----
import json
from IPython.display import Image, display

assert PIPELINE_MODE in ("v1", "v2"), "PIPELINE_MODE must be 'v1' or 'v2'"
WORK_NAME = f"tritonia_work_{PIPELINE_MODE}{WORK_SUFFIX}"
if PIPELINE_MODE == "v1":
    TRACKERS, MASK_ZONES = ["bytetrack"], False

def _auto_v1():
    if PIPELINE_MODE == "v1":
        return Path("/nonexistent/v1")
    if ON_KAGGLE:  # an attached baseline output (BASELINE_FOLDERS, first match preferred)
        hits = [p.parent for p in KAGGLE_INPUT.rglob("splits.json") if p.parent.name in BASELINE_FOLDERS]
        return sorted(hits, key=lambda p: BASELINE_FOLDERS.index(p.name))[0] \\
            if hits else Path("/nonexistent/v1")
    return Path.home() / BASELINE_FOLDERS[0]

HOME_WORK = KAGGLE_WORKING if ON_KAGGLE else Path.home()
if TEST_MODE:  # fake Hermissenda-style videos (960x540) with the same label flaws as the real data
    DATA = SCRATCH / "_test" / "raw_video"
    WORK = (HOME_WORK / WORK_NAME if WORK_DIR == "auto" else Path(WORK_DIR)) / "_test"
    V1_WORK = Path("/nonexistent/v1")
    if not any(DATA.glob("*.mdf")):
        make_fake_dataset(DATA, frames=900, flaws=True, kind="video")
    S = dict(model="yolo11n.pt", epochs=15, batch=16, name="test", degrade_frames=200, kinds=["blur", "frame_step"],
             overrides=dict(box=30, stride=5, imgsz=480, match_dist=15.0))
    print("TEST MODE: fake videos with label flaws, tiny model. Turn TEST_MODE off for the real run.")
else:
    DATA = (find_data_root(KAGGLE_INPUT) if ON_KAGGLE else Path.home() / "tritonia_raw") if DATA_DIR == "auto" else Path(DATA_DIR)
    WORK = HOME_WORK / WORK_NAME if WORK_DIR == "auto" else Path(WORK_DIR)
    V1_WORK = _auto_v1() if V1_WORK_DIR == "auto" else Path(V1_WORK_DIR)
    _auto = lambda v: None if v == "auto" else v
    S = dict(model=MODEL, epochs=EPOCHS, batch=BATCH, name=RUN_NAME, degrade_frames=DEGRADE_MAX_FRAMES, kinds=None,
             overrides=dict(box=_auto(BOX), stride=_auto(STRIDE), max_gap=_auto(MAX_GAP), imgsz=_auto(IMGSZ),
                            match_dist=_auto(MATCH_DIST)))
CROPS = SCRATCH / (f"_test_yolo_{PIPELINE_MODE}" if TEST_MODE else f"yolo_{PIPELINE_MODE}")

# Kaggle: /kaggle/working starts empty each session. If a previous run of THIS notebook is attached
# as input, copy its work folder back (file times kept, so finished steps are recognised and skipped).
if ON_KAGGLE and not (WORK / "meta.json").exists():
    prev = [p.parent for p in KAGGLE_INPUT.rglob("environment.json")
            if p.parent.name == WORK.name and p.parent != WORK]
    if prev:
        print(f"Continuing from attached previous output: {prev[0]}")
        shutil.copytree(prev[0], WORK, dirs_exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
print(f"mode: {PIPELINE_MODE}  model: {MODEL}\\ndata: {DATA}\\nwork: {WORK}\\ncrops (scratch): {CROPS}\\n"
      f"baseline for split + comparison ({BASELINE_LABEL}): {V1_WORK}")

def newer_than(path, ref):
    return Path(path).exists() and Path(ref).exists() and os.path.getmtime(path) > os.path.getmtime(ref)

import importlib.metadata as md_
def _v(p):
    try: return md_.version(p)
    except Exception: return None
save_json(WORK / "environment.json", {
    "notebook": PIPELINE_VERSION, "on_kaggle": ON_KAGGLE, "python": sys.version.split()[0],
    "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    **{p: _v(p) for p in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "tifffile", "scipy", "lap")},
    "settings": dict(S) | {"mode": PIPELINE_MODE, "mask": MASK_ZONES, "trackers": TRACKERS},
})
print("Notebook version:", PIPELINE_VERSION)
'''

DOWNLOAD = '''
# ---- Step 1: data (Kaggle: attached dataset; PC: optional rclone download from OneDrive) ----
if not ON_KAGGLE and not TEST_MODE and RCLONE_SOURCE:
    if not shutil.which("rclone"):
        raise RuntimeError("rclone is not installed: get it from https://rclone.org/downloads/ then run `rclone config`")
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Copying {RCLONE_SOURCE} -> {DATA}  (files already here are skipped; progress every 60 s)")
    p = subprocess.Popen(["rclone", "copy", RCLONE_SOURCE, str(DATA), "--transfers", "4",
                          "--stats", "60s", "--stats-one-line", "--stats-log-level", "NOTICE"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    if p.wait() != 0:
        raise RuntimeError("rclone failed (see above). Run All again to resume the download.")
days_here = [d for d in find_days(DATA) if d.tif and d.mdf]
if not days_here:
    raise RuntimeError(f"No file with both media (TIF/video) and an .mdf under {DATA}.")
PROF = resolve_profile(days_here, "auto", **S["overrides"])
save_json(WORK / "profile.json", PROF)
print(f"{len(days_here)} labelled file(s) found in {DATA}.")
print(f"Profile: {PROF['name']}  ({PROF['seconds_per_frame']} s per frame, {PROF['grid'][0] * PROF['grid'][1]} camera(s) per file)")
for k in ("box", "stride", "max_gap", "imgsz", "match_dist", "track_step", "track_buffer_frames"):
    print(f"   {k:>20}: {PROF[k]}")
'''

AUDIT = '''
# ---- Step 2: audit ----
summary = run_audit(DATA, WORK, max_gap=PROF["max_gap"], box=PROF["box"], previews=2, profile=PROF["name"])
if summary["days_with_problems"]:
    print("\\nCHECK audit.csv: some days have problems (they are skipped if unreadable or unlabelled)")
for p in sorted(q for q in (WORK / "audit").glob("*.png") if not q.name.startswith("zone_"))[:3]:
    display(Image(str(p), width=1000))
print("Red = clicked point, yellow = filled-in point. Both should sit on slugs; the square should be about slug-sized.")
zone_imgs = sorted((WORK / "audit").glob("zone_*.png"))
print(f"\\n{summary['unlabelled_zones']} unlabelled zone(s). Below: LEFT = 10 frames before a track starts (or after it ends).")
print("If a slug already sits in the yellow circle on the left, the annotator missed it there -> v2 masks/ignores that spot.")
for p in zone_imgs[:4]:
    display(Image(str(p), width=700))
'''

PSEUDO = '''
# ---- Step 2b: pseudo-labels from the teacher (only when SELF_TRAIN) ----
REVIEW_DECISIONS, REVIEW_ITEMS = {}, []
if REVIEW:
    # Kaggle: search the attached inputs; PC: REVIEW = the folder holding both files ("auto" = off)
    _src = KAGGLE_INPUT if REVIEW == "auto" and ON_KAGGLE else (Path(REVIEW) if REVIEW != "auto" else None)
    _files = sorted(_src.rglob("review_decisions_*.json")) if _src and _src.is_dir() else []
    _items = sorted(_src.rglob("review_items.json")) if _src and _src.is_dir() else []
    if _files and _items:
        REVIEW_DECISIONS = load_decisions(_files)
        REVIEW_ITEMS = load_json(_items[0])["items"]
        print(f"Label review: {len(REVIEW_DECISIONS)} decisions from {[f.name for f in _files]}")
    elif _files or _items:
        print("Label review: need both review_decisions_*.json and slug_review/review_items.json; ignoring it.")
PSEUDO_DONE, PSEUDO_SIG = not SELF_TRAIN, False
if SELF_TRAIN:
    teachers = sorted((p for p in V1_WORK.glob("runs/*/weights/best.pt") if "_superseded_" not in str(p)),
                      key=lambda p: p.stat().st_mtime)
    if not teachers:
        raise RuntimeError(f"No teacher model in {V1_WORK}: attach the output of the YOLO11s v2 run (tritonia_work_v2).")
    TEACHER = teachers[-1]
    if not (WORK / "splits.json").exists():  # the student must use the teacher's split
        save_json(WORK / "splits.json", load_json(V1_WORK / "splits.json"))
    print("Teacher:", TEACHER)
    ps = run_pseudolabel(WORK, DATA, TEACHER, profile=PROF, frame_step=PSEUDO_FRAME_STEP, device=DEVICE,
                         deadline=DEADLINE - (RESERVE_HOURS + 4.0) * 3600 if DEADLINE else None)
    PSEUDO_DONE = ps["complete"]
    PSEUDO_SIG = ps["fingerprint"] if PSEUDO_DONE else False  # changes when the pseudo-labels change -> rebuild
    if PSEUDO_DONE and REVIEW_DECISIONS:
        kept = filter_pseudo(WORK / "gt", REVIEW_DECISIONS)
        PSEUDO_SIG = f"{PSEUDO_SIG}+review-{decisions_sha(REVIEW_DECISIONS)}"
        print(f"Label review: pseudo tracks kept {kept['kept_reviewed']}, dropped {kept['dropped']}, "
              f"not reviewed (kept) {kept['unreviewed']}")
    if not PSEUDO_DONE:
        print("Pseudo-labelling not finished this session: training waits for the next run (attach this output).")
else:
    print("SELF_TRAIN is False: no pseudo-labels.")
'''

PREPARE = '''
# ---- Step 3: prepare (reuses v1's split if found). Crops are only rebuilt when training needs them. ----

settings = prepare_settings(PROF, MASK_ZONES, PIPELINE_MODE, pseudo=PSEUDO_SIG)
splits_now = load_json(WORK / "splits.json") or load_json(V1_WORK / "splits.json")
meta = load_json(WORK / "meta.json", {})
run_dir = WORK / "runs" / S["name"]
LAST, WEIGHTS = run_dir / "weights" / "last.pt", run_dir / "weights" / "best.pt"
def train_finished():
    return LAST.exists() and torch.load(LAST, map_location="cpu", weights_only=False).get("epoch", -1) == -1
same_settings = all(meta.get(k) == v for k, v in settings.items()) and (WORK / "splits.json").exists()
gt_ready = same_settings and all((WORK / "gt" / f"{safe(d.day)}.csv").exists() for d in days_here
                                 if any(k.rsplit("#c", 1)[0] == d.day for k in load_json(WORK / "splits.json", {})))
sig_ok = same_settings and run_signature(WORK, S["name"]) == meta.get("signature")
if not PSEUDO_DONE:
    print("Waiting for pseudo-labels (step 2b) before preparing training data.")
elif gt_ready and sig_ok and train_finished():
    print("Labels prepared and model already trained on them: skipping (no crops needed).")
elif gt_ready and (CROPS / "data.yaml").exists() and meta.get("crops_dir") == str(CROPS):
    print("Already prepared with these settings: skipping.")
else:
    run_prepare(DATA, WORK, profile=PROF, workers=4, mask=MASK_ZONES, mode=PIPELINE_MODE,
                splits_from=V1_WORK / "splits.json", crops_dir=CROPS, pseudo=PSEUDO_SIG)
meta = load_json(WORK / "meta.json", {})
splits = load_json(WORK / "splits.json")
v1_splits = load_json(V1_WORK / "splits.json")
SAME_SPLIT_AS_V1 = v1_splits == splits
print(f"Same split as {BASELINE_LABEL}:", SAME_SPLIT_AS_V1 if v1_splits else f"no {BASELINE_LABEL} split found")
for sp in ("train", "val", "test"):
    print(f"{sp}: {units_in_split(splits, sp)}")
'''

TRAIN = '''
# ---- Step 4: train. Resumes if paused/interrupted; retrains if the prepared data changed. ----
TRAINING_DONE = False
if run_dir.exists() and run_signature(WORK, S["name"]) not in (None, meta.get("signature")):
    old = run_dir.with_name(f"{run_dir.name}_superseded_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir.rename(old)
    print(f"Settings/split changed since this model was trained: old run kept as {old.name}, retraining.")
train_deadline = DEADLINE - RESERVE_HOURS * 3600 if DEADLINE else None
if not PSEUDO_DONE:
    print("Skipped: pseudo-labels not finished yet.")
elif train_finished():
    print("Training already finished on the current data: skipping.")
    TRAINING_DONE = True
else:
    if not (CROPS / "data.yaml").exists():  # e.g. a new Kaggle session: rebuild crops in /tmp
        run_prepare(DATA, WORK, profile=PROF, workers=4, mask=MASK_ZONES, mode=PIPELINE_MODE,
                    splits_from=V1_WORK / "splits.json", crops_dir=CROPS, pseudo=PSEUDO_SIG)
    if LAST.exists():
        print("Resuming training from", LAST)
        result = run_train(WORK, name=S["name"], resume=True, device=DEVICE, deadline=train_deadline)
    else:
        result = run_train(WORK, model=S["model"], name=S["name"], epochs=S["epochs"], imgsz=PROF["imgsz"],
                           batch=S["batch"], device=DEVICE, workers=WORKERS, deadline=train_deadline)
    TRAINING_DONE = result is not None
if (run_dir / "results.png").exists():
    display(Image(str(run_dir / "results.png"), width=1000))
if not TRAINING_DONE:
    print("\\nTRAINING PAUSED to stay inside the session limit. Steps 5-8 are skipped this session.")
    print("Next: Save Version, then in a new version Add Input -> this notebook's output, and Run All.")
print("Weights:", WEIGHTS)
'''

TRACK = '''
# ---- Step 5: track the validation days with each tracker, score, pick the better tracker ----
COLS = ["IDF1", "IDR", "MOTA", "recall", "precision", "click_recall", "id_switches", "preds_per_unlabelled_frame",
        "ignored_in_zones"]
BEST_TRACKER, FILTER = None, None

def track_and_score(split, tracker, label):
    out = WORK / "tracks" / f"{split}_{tracker}"
    if run_is_current(out, WEIGHTS, imgsz=PROF["imgsz"], tracker=tracker, frame_step=PROF["track_step"], degrade=None,
                      max_frames=None):
        print(f"{split}/{tracker}: already tracked with these weights + settings: skipping tracking.")
    elif hours_left() < 0.25:
        print(f"{split}/{tracker}: not enough session time left; it runs next session.")
        return None
    else:
        run_tracking(WORK, DATA, WEIGHTS, split, out, imgsz=PROF["imgsz"], device=DEVICE, tracker=tracker,
                     frame_step=PROF["track_step"], profile=PROF)
    m = evaluate(WORK, out, PROF["match_dist"], quiet=True)
    print(f"\\n== {label}: {split} / {tracker} ==")
    mf = evaluate(WORK, out, PROF["match_dist"], quiet=True, save=False, track_filter=FILTER) if FILTER else None
    for k in COLS:
        print(f"{k:>28}: {m[k]}" + (f"    (with track filter: {mf[k]})" if mf else ""))
    return m

if TRAINING_DONE:
    val_scores = {t: track_and_score("val", t, "VAL (development numbers, used for choosing)") for t in TRACKERS}
    val_scores = {t: m for t, m in val_scores.items() if m is not None}
    if len(val_scores) == len(TRACKERS):
        BEST_TRACKER = max(val_scores, key=lambda t: val_scores[t]["IDF1"])
        save_json(WORK / "best_tracker.json", {"tracker": BEST_TRACKER, "val": val_scores})
        print(f"\\nBest tracker on val (by IDF1): {BEST_TRACKER}. Used for degradation and the test set.")
        if TRACK_FILTER:
            print("\\nTuning the track filter on val (slugs are slow and stay for minutes):")
            FILTER, ftable = tune_track_filter(WORK, WORK / "tracks" / f"val_{BEST_TRACKER}", PROF["match_dist"])
            save_json(WORK / "track_filter.json", {"tracker": BEST_TRACKER, "filter": FILTER, "table": ftable})
        with open(WORK / "tracks" / f"val_{BEST_TRACKER}" / "metrics_per_camera.csv") as fh:
            rows = list(csv.DictReader(fh))
        cols = ["day", "cam", "frames", "IDF1", "MOTA", "recall", "precision", "id_switches"]
        print("\\n" + "  ".join(f"{c:>18}" if c == "day" else f"{c:>11}" for c in cols))
        for r in rows:
            print("  ".join(f"{r[c]:>18}" if c == "day" else f"{r[c]:>11}" for c in cols))
else:
    print("Skipped: training not finished yet.")
'''

DEGRADE = '''
# ---- Step 6: degradation curves (with the better tracker); stops before the session limit ----
if RUN_DEGRADE and BEST_TRACKER:
    rows = run_degrade(WORK, WEIGHTS, data=DATA, split="val", kinds=S["kinds"], dist=PROF["match_dist"], device=DEVICE,
                       imgsz=PROF["imgsz"], max_frames=S["degrade_frames"], tracker=BEST_TRACKER, track_filter=FILTER,
                       deadline=DEADLINE - 0.5 * 3600 if DEADLINE else None)
    png = WORK / "degrade" / f"val_{BEST_TRACKER}" / "curves.png"
    if png.exists():
        display(Image(str(png), width=1000))
else:
    print("Skipped:", "RUN_DEGRADE is False" if not RUN_DEGRADE else "no tracker chosen yet (step 5 not finished)")
'''

TEST = '''
# ---- Step 7: locked test set ----
if RUN_TEST_SPLIT and BEST_TRACKER:
    test_scores = track_and_score("test", BEST_TRACKER, "TEST (report this number)")
elif RUN_TEST_SPLIT:
    print("Waiting for step 5 to finish (next session).")
else:
    print("RUN_TEST_SPLIT is False: test days untouched. Tune on val; run test once at the end.")
'''

COMPARE = '''
# ---- Step 8: v1 vs v2 on the same days and the same (v2) labels ----
def compare(split):
    # baseline's tracks: its best tracker (v2 runs), else v1 mode's tracks/<split>_bytetrack,
    # else the old v1 notebook's tracks/<split>
    best = (load_json(V1_WORK / "best_tracker.json", {}) or {}).get("tracker")
    cands = ([V1_WORK / "tracks" / f"{split}_{best}"] if best else []) + [
        V1_WORK / "tracks" / f"{split}_bytetrack", V1_WORK / "tracks" / split]
    v1_out = next((p for p in cands if (p / "run.json").exists()), cands[-1])
    v1_tracker = (load_json(v1_out / "run.json", {}) or {}).get("tracker", "bytetrack")
    entries = []
    if (v1_out / "run.json").exists():
        entries.append((f"{BASELINE_LABEL} ({v1_tracker})", v1_out))
    for t in TRACKERS:
        if (WORK / "tracks" / f"{split}_{t}" / "run.json").exists():
            entries.append((f"{THIS_LABEL} ({t})", WORK / "tracks" / f"{split}_{t}"))
    if len(entries) < 2 or not entries[0][0].startswith(BASELINE_LABEL):
        print(f"{split}: nothing to compare ({BASELINE_LABEL} tracks found: {(v1_out / 'run.json').exists()}).")
        return []
    if not SAME_SPLIT_AS_V1:
        print(f"WARNING: {BASELINE_LABEL} and this run used different splits: not a like-for-like comparison.")
    rows = []
    if REVIEW_ITEMS:
        n_added = write_added(WORK / "gt", REVIEW_ITEMS, REVIEW_DECISIONS, PROF["match_dist"])
        print(f"Label review: {sum(v['slugs'] for v in n_added.values())} confirmed missed slugs added as labels")
    rules = [(False, None, "v1-style (strict)", False), (True, None, "v2 (zones ignored)", False)]
    if FILTER:  # the same filter (tuned on THIS run's val) applied to every pipeline
        rules.append((True, FILTER, "zones ignored + track filter", False))
    if REVIEW_ITEMS:  # confirmed missed slugs become ground truth (same for every pipeline)
        rules.append((True, None, "corrected labels (review)", True))
    for zones_rule, flt, label, added in rules:
        for name, out in entries:
            m = evaluate(WORK, out, PROF["match_dist"], quiet=True, ignore_zones=zones_rule, save=False,
                         track_filter=flt, added_labels=added)
            rows.append({"split": split, "scoring": label, "pipeline": name, **{k: m[k] for k in COLS}})
    hdr = ["scoring", "pipeline", *COLS]
    print(f"\\n== {split.upper()}: {BASELINE_LABEL} vs {THIS_LABEL}, same recordings, same labels ==")
    print("  ".join(f"{h:>20}" for h in hdr))
    for r in rows:
        print("  ".join(f"{str(r[h]):>20}" for h in hdr))
    return rows

if PIPELINE_MODE == "v1":
    cmp_rows = []
    print("This is the v1 run: nothing to compare. Run the notebook again with PIPELINE_MODE = 'v2' "
          "(on Kaggle: attach this output) and its step 8 compares the two.")
elif TEST_MODE:
    cmp_rows = []
    print("TEST_MODE: comparison skipped (v1's test mode used different fake data). It runs on the real data.")
elif not BEST_TRACKER:
    cmp_rows = []
    print("Skipped: step 5 not finished yet.")
else:
    cmp_rows = compare("val") + (compare("test") if RUN_TEST_SPLIT else [])
if cmp_rows:
    with open(WORK / f"comparison_{safe(BASELINE_LABEL)}_{safe(THIS_LABEL)}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cmp_rows[0]))
        w.writeheader()
        w.writerows(cmp_rows)
    print(f"\\nSaved {WORK / f'comparison_{safe(BASELINE_LABEL)}_{safe(THIS_LABEL)}.csv'}")
    print("Read it as: 'strict' rows punish detections of unlabelled slugs; 'zones ignored' rows don't.")
    print("If v2 also wins under strict scoring, its training fixes helped; if only with zones ignored, it is the scoring rule.")
'''

BUNDLE = '''
# ---- Step 9: status + bundle the small result files (no images, no weights) ----
import zipfile
status = {
    "training_done": TRAINING_DONE, "best_tracker": BEST_TRACKER,
    "degrade": load_json(WORK / "degrade" / f"val_{BEST_TRACKER}" / "status.json") if BEST_TRACKER else None,
    "test_run": bool(RUN_TEST_SPLIT and BEST_TRACKER), "hours_used": round((time.time() - SESSION_START) / 3600, 2),
}
save_json(WORK / "status.json", status)
bundle = WORK / f"results_bundle_{PIPELINE_MODE}{WORK_SUFFIX}.zip"
pats = ["status.json", "pseudo_report.json", "environment.json", "profile.json", "best_tracker.json", "track_filter.json", "comparison_*.csv",
        "audit/audit.csv", "audit/audit.json", "prepare_report.json", "splits.json", "meta.json",
        "runs/*/results.csv", "runs/*/results.png", "runs/*/args.yaml",
        "tracks/*/metrics.json", "tracks/*/metrics_per_camera.csv", "tracks/*/run.json",
        "degrade/*/curves.csv", "degrade/*/curves.png", "degrade/*/status.json"]
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for pat in pats:
        for f in WORK.glob(pat):
            z.write(f, f.relative_to(WORK))
done = TRAINING_DONE and BEST_TRACKER and (not RUN_DEGRADE or (status["degrade"] or {}).get("complete"))
print("ALL STEPS DONE." if done else
      "NOT FINISHED: Save Version, then start a new version with this output attached (Add Input) and Run All.")
print(status)
print(f"Results to bring back: {bundle} ({bundle.stat().st_size / 1e3:.0f} KB)")
'''


VARIANTS = {
    # the main notebook: yolo11s; its baseline is the v1-mode run (or the old v1 notebook's output)
    "standard": dict(out="Tritonia_Slug_Tracking_v2.ipynb", model="yolo11s.pt", run_name="slug_yolo11s",
                     work_suffix="", baseline_folders=("tritonia_work_v1", "tritonia_work"),
                     baseline_label="v1", this_label="v2", header=None),
    # same pipeline with a bigger detector; its baseline is the yolo11s v2 run (same split, same labels)
    "large": dict(out="Tritonia_Slug_Tracking_v2_large.ipynb", model="yolo11m.pt", run_name="slug_yolo11m",
                  work_suffix="_large", baseline_folders=("tritonia_work_v2",),
                  baseline_label="yolo11s", this_label="yolo11m", header="""
# Bigger model: YOLO11m (compare with the YOLO11s run)

Same pipeline as `Tritonia_Slug_Tracking_v2.ipynb`, but the detector is **YOLO11m** (about 20M parameters vs 9.4M
for YOLO11s). Everything else (profile, image size, epochs, split) is the same, so the comparison measures model
size only. Output goes to `tritonia_work_v2_large`, so it never overwrites the YOLO11s run.

**Run it after the YOLO11s v2 run.** On Kaggle, attach the data parts **and the YOLO11s v2 run's output**
(the folder `tritonia_work_v2`). This notebook then reuses that run's split, and step 8 prints **YOLO11s vs YOLO11m**
on the same validation recordings and labels.

**Is it worth it?** Look at the YOLO11s run's `results.png` first. If training and validation detection scores are
both low, a bigger model may help. If training is high but validation is much lower, it is overfitting the
training dates: a bigger model will likely do worse. YOLO11m trains about 2-3x slower, so expect more sessions.
"""),
    # self-training: the YOLO11s v2 run is the teacher (pseudo-labels on training videos) and the baseline
    "selftrain": dict(out="Tritonia_Slug_Tracking_v2_selftrain.ipynb", model="yolo11s.pt", run_name="slug_yolo11s_self",
                      work_suffix="_selftrain", baseline_folders=("tritonia_work_v2",),
                      baseline_label="teacher (v2)", this_label="self-trained",
                      settings=[("SELF_TRAIN = False", "SELF_TRAIN = True "), ("EPOCHS = 100", "EPOCHS = 40 "),
                                ('TRACKERS = ["bytetrack", "distance"]', 'TRACKERS = ["distance"]'),
                                ("RUN_DEGRADE = True", "RUN_DEGRADE = False")],
                      header="""
# Self-training (pseudo-labels): fix the missing labels

The 12 Nov audit found many real *Hermissenda* that were never clicked. In training they are taught as background,
which fits both runs overfitting (validation loss rising while training loss falls).

This notebook uses the **YOLO11s v2 run as a teacher**: it tracks the 50 **training** videos and keeps only tracks it
is sure about (>= 12 detections at every 10th frame, i.e. >= 2 min; median speed <= 1.5 px/s; mean confidence >= 0.5)
that are **not** an already-labelled slug. Those become extra labels on **training images only**. A fresh YOLO11s is
then trained on real + pseudo labels (40 epochs: both earlier runs peaked by epoch 19-31) and scored on the same
validation videos with the professor's labels only, so the comparison with the teacher is fair.

**Attach:** the data parts **and the output of the YOLO11s v2 run** (`tritonia_work_v2`; teacher, split and baseline).
**Cost:** about 1.5 h pseudo-labelling + 0.7 h preparing + about 3.5 h training + 0.5 h validation on a T4.
Step 8 prints **teacher vs self-trained**. Keep `RUN_TEST_SPLIT = False`: the test videos were already used once.
"""),
    # self-training again, with the label review applied: only pseudo tracks a reviewer marked "slug" are kept
    "selftrain_reviewed": dict(out="Tritonia_Slug_Tracking_v2_selftrain_reviewed.ipynb", model="yolo11s.pt",
                               run_name="slug_yolo11s_self_rev", work_suffix="_selftrain_reviewed",
                               baseline_folders=("tritonia_work_v2",),
                               baseline_label="teacher (v2)", this_label="self-trained (reviewed)",
                               settings=[("SELF_TRAIN = False", "SELF_TRAIN = True "), ("EPOCHS = 100", "EPOCHS = 40 "),
                                         ('TRACKERS = ["bytetrack", "distance"]', 'TRACKERS = ["distance"]'),
                                         ("RUN_DEGRADE = True", "RUN_DEGRADE = False")],
                               extra_after_paths="review", header="""
# Self-training with reviewed pseudo-labels

Same as `Tritonia_Slug_Tracking_v2_selftrain.ipynb`, but the 360 pseudo-label tracks were reviewed (13 Nov; AI review,
human spot-check 29/30): only the **181 marked "slug"** are used; "not a slug" and "unsure" are dropped. Everything
else is unchanged (teacher, split, 40 epochs, distance tracker), so the comparison measures the cleaning only.

**Attach:** the data, the **"Sea slug v2 test"** output (teacher + split + baseline), the **"Sea slug selftrain test"**
output (its pseudo-label tracks are reused: no re-tracking) and the **"Sea slug label review"** output
(`review_items.json`). The review decisions are built into this notebook. Step 8 also prints corrected-label rows.
**Cost:** about 0.7 h preparing + 3.5 h training + 0.5 h validation on a T4. `RUN_TEST_SPLIT` stays False.
"""),
    # the first student's recipe with only the detector changed: YOLO11s -> YOLO26s (same teacher, same 360 pseudo tracks)
    "selftrain_yolo26": dict(out="Tritonia_Slug_Tracking_v2_selftrain_yolo26.ipynb", model="yolo26s.pt",
                             run_name="slug_yolo26s_self", work_suffix="_selftrain_yolo26",
                             baseline_folders=("tritonia_work_v2",),
                             baseline_label="teacher (v2)", this_label="self-trained (YOLO26s)",
                             settings=[("SELF_TRAIN = False", "SELF_TRAIN = True "), ("EPOCHS = 100", "EPOCHS = 40 "),
                                       ('TRACKERS = ["bytetrack", "distance"]', 'TRACKERS = ["distance"]'),
                                       ("RUN_DEGRADE = True", "RUN_DEGRADE = False"),
                                       ('REVIEW = "auto"', 'REVIEW = ""    ')],
                             extra_after_paths="reuse_pseudo", header="""
# Self-training with YOLO26s: does the newer detector help?

The first self-trained model's recipe, with **only the detector changed** (YOLO11s → YOLO26s). Same teacher (the v2
model), the **same 360 pseudo-label tracks** (all of them, unfiltered: `REVIEW = ""`), same split, 40 epochs, image
size 960, distance tracker. The optimizer is the same too: `optimizer=auto` picks MuSGD for any run over 10,000 batches.

**Attach:** the data, the **"Sea slug v2 test"** output (teacher + split + baseline) and the **"Sea slug selftrain
test"** output (its pseudo-label tracks are reused: no re-tracking). Do **not** attach the label review here.
**Cost:** about 0.7 h preparing + 3.5–4 h training + 0.5 h validation on a T4. `RUN_TEST_SPLIT` stays False.

**Deciding:** step 8 prints teacher vs YOLO26s. The real decision is YOLO26s vs the YOLO11s student, made by the rule
in RESULTS.md (written before this run): review round 3 of YOLO26s's own new tracks, then `compare_models.py`.
"""),
}


def review_cell() -> str:
    """Cell for the reviewed self-training variant: the review decisions (embedded, item ids only), the review items
    (from the attached label-review output) and the earlier run's pseudo-label tracks (reused, no re-tracking)."""
    decisions = {}
    for f in sorted((HERE / "review_decisions").glob("review_decisions_*.json")):
        decisions.update(json.loads(f.read_text())["decisions"])
    return f'''# ---- Label review: decisions (built in), review items and earlier pseudo-label tracks ----
REVIEW_DECISIONS_BUILTIN = {json.dumps(decisions, sort_keys=True)}
_rdir = SCRATCH / "label_review"
_rdir.mkdir(parents=True, exist_ok=True)
save_json(_rdir / "review_decisions_builtin.json", {{"decisions": REVIEW_DECISIONS_BUILTIN}})
_items = sorted(KAGGLE_INPUT.rglob("review_items.json")) if ON_KAGGLE else sorted(Path.home().glob("slug_review*/review_items.json"))
if _items:
    shutil.copy2(_items[0], _rdir / "review_items.json")
    REVIEW = str(_rdir)
    print(f"Label review: {{len(REVIEW_DECISIONS_BUILTIN)}} decisions built in; items from {{_items[0].parent}}")
elif TEST_MODE:
    REVIEW = ""
    print("TEST_MODE: no label review.")
else:
    raise RuntimeError("review_items.json not found: attach the 'Sea slug label review' output (Add Input -> Your Work).")
''' + reuse_pseudo_cell()


def reuse_pseudo_cell() -> str:
    """Copy the first self-training run's pseudo-label tracks (same teacher, so run_is_current accepts them):
    the same 360 tracks without re-tracking the 50 training videos."""
    return '''# ---- Reuse the first self-training run's pseudo-label tracks (same teacher: no re-tracking) ----
_old = [p for p in (KAGGLE_INPUT.rglob("tracks/pseudo_distance") if ON_KAGGLE else [])
        if p.parents[1].name == "tritonia_work_v2_selftrain"]
_dst = WORK / "tracks" / "pseudo_distance"
if _old and not _dst.exists():
    shutil.copytree(_old[0], _dst)
    print(f"Reusing {sum(1 for _ in _dst.iterdir())} pseudo-label track folders from {_old[0]}")
elif not _old and not TEST_MODE:
    print("Earlier pseudo-label tracks not attached: the teacher will track the training videos again (about 1.5 GPU h).")
'''


def build(variant: str = "standard"):
    v = VARIANTS[variant]
    version = pipeline_version()
    settings = SETTINGS.replace('MODEL = "yolo11s.pt"', f'MODEL = "{v["model"]}"').replace(
        'RUN_NAME = "slug_yolo11s"', f'RUN_NAME = "{v["run_name"]}"')
    for old, new in v.get("settings", []):
        assert settings.count(old) == 1, old
        settings = settings.replace(old, new)
    variant_cell = (f'# variant: {variant} (set when the notebook was built)\n'
                    f'PIPELINE_VERSION = "{version}"\n'
                    f'WORK_SUFFIX = "{v["work_suffix"]}"            # this run writes tritonia_work_<mode>{v["work_suffix"]}\n'
                    f'BASELINE_FOLDERS = {v["baseline_folders"]!r}  # output folder(s) of the run to compare with\n'
                    f'BASELINE_LABEL, THIS_LABEL = "{v["baseline_label"]}", "{v["this_label"]}"\n')
    cells = ([md(v["header"])] if v["header"] else []) + [md(INTRO), code(settings), code(SETUP),
             md("### Library code\nThe cells below define the pipeline. They are hidden; nothing to edit."),
             code(variant_cell, hidden=True)]
    cells += [code(library_code(HERE / m), hidden=True) for m in MODULES]
    cells += [
        md("## Run"), code(PATHS),
        *([md("### Label review"), code(review_cell())] if v.get("extra_after_paths") == "review" else []),
        *([md("### Reuse pseudo-labels"), code(reuse_pseudo_cell())] if v.get("extra_after_paths") == "reuse_pseudo"
          else []),
        md("### Step 1 · Data and profile"), code(DOWNLOAD),
        md("### Step 2 · Audit\nChecks every file, shows click previews and the unlabelled-zone close-ups."), code(AUDIT),
        md("### Step 2b · Pseudo-labels (self-training only)\nThe baseline run's model labels confident, slow, "
           "long-lived slugs on the training videos that the annotator never clicked. Training images only."),
        code(PSEUDO),
        md("### Step 3 · Prepare\nSplit (the baseline run's if available, locked), clean + gap-fill tracks, "
           "mask unlabelled zones (v2), training images + YOLO labels."), code(PREPARE),
        md("### Step 4 · Train"), code(TRAIN),
        md("### Step 5 · Track + score (validation)\n**IDF1** is the main number. Val numbers are for choosing "
           "settings; only the locked test (step 7) is the result."), code(TRACK),
        md("### Step 6 · How bad can the imagery get?"), code(DEGRADE),
        md("### Step 7 · Locked test set"), code(TEST),
        md(f"### Step 8 · {v['baseline_label']} vs {v['this_label']}"), code(COMPARE),
        md("### Step 9 · Results to bring back"), code(BUNDLE),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    out = HERE / v["out"]
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"Wrote {out} ({len(cells)} cells, {version}, model {v['model']})")


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or list(VARIANTS)):
        build(name)
