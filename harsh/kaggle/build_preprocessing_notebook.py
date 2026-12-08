"""Builds Lobster_Preprocessing_Screen.ipynb (readable cells, no hidden code).

Screening experiment after the diffusion arm lost (0.449 vs 0.463, 28 Oct 2026): five ways to raise accuracy, each
compared with the same raw baseline on our human-labelled validation split, same seed and evaluator as
Lobster_Diffusion_Enhancement_Training.ipynb.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: five ways to beat the raw baseline (canonical-v2)

| Arm | Train images | Scored on | Model / size |
|---|---|---|---|
| `baseline` | raw | raw | YOLO11n, 960 (reused weights, AP50-95 0.463) |
| `diffaug` | raw **+** DM_underwater-enhanced copies of the same train frames | raw | YOLO11n, 960 |
| `clahe` | CLAHE on lightness (LAB L), colour kept | CLAHE frames | YOLO11n, 960 |
| `gray` | strongest-channel grayscale (team's `Lobster_Strongest_Channel_Grayscale` algorithm) | grayscale frames | YOLO11n, 960 |
| `img1280` | raw | raw | YOLO11n, **1280** |
| `yolo11s` | raw | raw | **YOLO11s**, 960 |

**Why these.** Diffusion as preprocessing lost on dark/low-contrast frames and doubled false positives (its
sharpening amplified seabed grain ~2.2×). `diffaug` keeps raw frames at test time and only uses the enhanced copies
as extra training variety (no enhancement cost at deployment). `clahe` and `gray` are fast classical
preprocessing (well under 1 s per frame); the same function is applied to train, val and, through the evaluator's
`preprocess`, to scoring. `img1280` and `yolo11s` test HANDOFF §10.7: the median lobster is ~22 px wide.

**Fair comparison.** Same canonical-v2 split, seed 42, 60 epochs, patience 20, evaluator and paired group bootstrap.
`img1280` and `yolo11s` change the recipe on purpose. Known confound: `diffaug` sees twice the images per epoch.
One seed: a screening result; adoption needs the 5-fold, 2-seed rule in `docs/EVALUATION.md`.

**Inputs to attach (Add Input):**
1. `lobster-kit` (canonical-v2 labels + evaluator).
2. The original images (`UnderWater Lobster Detection`).
3. `notebook907ff4204f` output (baseline weights, `BASELINE_WEIGHTS = "find"`).
4. `notebookf331b4e516` output (the 1,982 DM_underwater frames in `diffusion_enhanced/`), for `diffaug`.

Then **GPU T4**, Internet on, **Save Version → Save & Run All**. Download `lobster_results.zip`; it is rewritten after
every arm, so a run cut short still holds the finished arms.

**Time (estimate, not measured for the new arms):** ~20 min input fetch; ~25 min each for `clahe` and `gray`,
~50 min `diffaug`, ~45 min `img1280`, ~50 min `yolo11s`. About 4–4.5 h in total.
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
import os
from pathlib import Path

SMOKE_TEST   = os.environ.get("LOBSTER_SMOKE") == "1"   # True = tiny fast run (results meaningless)

MODEL        = "yolo11n.pt"   # baseline recipe
IMGSZ        = 960
EPOCHS       = 60
PATIENCE     = 20
BATCH        = 8
SEED         = 42

RUN_ARMS = ["baseline", "clahe", "gray", "diffaug", "img1280", "yolo11s"]   # cheapest first
BASELINE_WEIGHTS = "find"     # earlier baseline best.pt (same recipe): a path, "find" (runs/baseline/weights/best.pt
                              # of an attached earlier run), or None to retrain

ARM_MODEL = {"yolo11s": "yolo11s.pt"}   # per-arm overrides of MODEL
ARM_IMGSZ = {"img1280": 1280}           # per-arm overrides of IMGSZ

# Arm "clahe": CLAHE on the L channel of CIELAB; colour (a, b) unchanged; black housing border kept as is
CLAHE_CLIP = 2.0
CLAHE_GRID = 8

# Arm "gray": strongest-channel grayscale, defaults of kaggle/build_grayscale_notebook.py
GRAY_LOW_PERCENTILE, GRAY_HIGH_PERCENTILE = 1, 99
GRAY_CLAHE_CLIP, GRAY_CLAHE_GRID, GRAY_CLAHE_MIX = 1.5, 8, 0.5
BLACK_THRESHOLD = 8

# Arm "diffaug": DM_underwater frames from the diffusion run (checked against its manifest)
DM_COMMIT = "cb7a4a5734b575279c16e52ffd1d3e21dd673fcf"
DM_SHA256 = "3869546f5350f481d9915fabc87aa4e424faa35c3c7d19c0325a2344daf21f6d"

INPUT = Path(os.environ.get("LOBSTER_INPUT", "/kaggle/input"))
WORK  = Path(os.environ.get("LOBSTER_WORK", "/kaggle/working"))       # saved output: results only
SCRATCH = Path(os.environ.get("LOBSTER_SCRATCH", "/tmp/lobster_scratch"))  # not saved: processed frames, views, runs
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(SCRATCH)   # Ultralytics downloads (yolo11n.pt, yolo11s.pt, AMP-check weights) land here
if not os.environ.get("LOBSTER_INPUT"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.177"], check=True)
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu" and not SMOKE_TEST:
    raise SystemExit("No GPU. In the right panel set Accelerator -> GPU T4 x1, or set SMOKE_TEST = True.")
""")

md("""## 3. Find the kit and our images
Same checks as the other notebooks. Folders named `diffusion_enhanced` (the attached diffusion run) are skipped here
and handled in section 5.""")
code(r"""
import json, hashlib, random, shutil, time
from collections import Counter
import numpy as np, cv2

IMG_EXT = {".png", ".jpg", ".jpeg"}

kit_hits = sorted(INPUT.rglob("canonical_v2/images.json"))
assert kit_hits, "lobster_kit not found. Attach the lobster-kit dataset (Add Input)."
CANON = kit_hits[0].parent
sys.path.insert(0, str(CANON.parent))
from underwater_lobster import canonical as C, evaluation as E

summary = json.loads((CANON / "summary.json").read_text())
assert summary["version"] == "canonical-v2", summary["version"]
records    = C.load(CANON)
conditions = json.loads((CANON / "conditions.json").read_text())["images"]
LABELS = CANON / "labels"

by_stem, all_paths = {}, {}
for dirpath, dirnames, files in os.walk(INPUT, followlinks=True):
    if {"lobster_kit", "diffusion_enhanced"} & set(Path(dirpath).parts):
        dirnames[:] = []; continue
    for f in sorted(files):
        p = Path(dirpath) / f
        if p.suffix.lower() in IMG_EXT:
            all_paths.setdefault(p.stem, []).append(p)
            by_stem.setdefault(p.stem, p)
canon_ids = {r["id"] for r in records}
conflicts = [ps for stem, ps in all_paths.items() if stem in canon_ids
             and len(ps) > 1 and len({hashlib.md5(q.read_bytes()).hexdigest() for q in ps}) > 1]
if conflicts:
    raise SystemExit(f"{len(conflicts)} file names exist with DIFFERENT content, e.g. {[str(q) for q in conflicts[0]]}. "
                     "Attach only the raw images (remove enhanced/augmented datasets).")

def colour_spread(paths):
    s = [np.ptp(cv2.imread(str(q), cv2.IMREAD_REDUCED_COLOR_4).reshape(-1, 3).mean(0)) for q in paths]
    return float(np.median(s)) if s else None
sample = sorted(r["id"] for r in records if r["id"] in by_stem)[::10]
med = colour_spread([by_stem[s] for s in sample])
print(f"labelled images: median colour spread {med:.0f} (raw ~150, enhanced < 10)")
if med < 40:
    raise SystemExit("Our images look enhanced, not raw. Attach the original images.")

missing = [r["id"] for r in records if r["id"] not in by_stem]
if missing and not SMOKE_TEST:
    raise SystemExit(f"{len(missing)} canonical images not found, e.g. {missing[:3]}. Attach the original image dataset.")
records = [r for r in records if r["id"] in by_stem]
parts = C.partition(records, "holdout")
train_rows, val_rows = parts["train"], parts["val"]
if SMOKE_TEST:
    rnd = random.Random(0)
    rnd.shuffle(train_rows); rnd.shuffle(val_rows)
    train_rows, val_rows = train_rows[:24], val_rows[:12]
    EPOCHS, PATIENCE, IMGSZ, BATCH = 2, 2, 320, 4
    ARM_IMGSZ = {"img1280": 416}
tags = lambda rid: set(conditions.get(rid, {}).get("tags", []))
rec_by_id = {r["id"]: r for r in records}
print(f"train {len(train_rows)} | val {len(val_rows)} | test (not used) {len(parts['test'])}")
""")

md("## 4. Helpers")
code(r"""
def make_view(name, train_items, val_items):
    # items: (image_path, yolo_label_text, link_name). Symlinks images; writes labels.
    root = SCRATCH / "views" / name
    if root.exists():
        shutil.rmtree(root)
    for split, items in (("train", train_items), ("val", val_items)):
        (root / "images" / split).mkdir(parents=True); (root / "labels" / split).mkdir(parents=True)
        for img, text, link in items:
            (root / "images" / split / f"{link}{img.suffix}").symlink_to(img)
            (root / "labels" / split / f"{link}.txt").write_text(text)
    y = root / "data.yaml"
    y.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [lobster]\n")
    return y

def train(name, yaml_path, model, imgsz):
    from ultralytics import YOLO
    t0 = time.time()
    res = YOLO(model).train(data=str(yaml_path), epochs=EPOCHS, patience=PATIENCE, imgsz=imgsz,
                            batch=BATCH, seed=SEED, deterministic=True, device=DEVICE, workers=4, cache="ram",
                            project=str(SCRATCH / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    run, keep = Path(res.save_dir), WORK / "runs" / name   # copy results only; batch mosaics stay in scratch
    (keep / "weights").mkdir(parents=True, exist_ok=True)
    for f in ("weights/best.pt", "results.csv", "args.yaml", "results.png"):
        if (run / f).exists():
            shutil.copy2(run / f, keep / f)
    minutes = (time.time() - t0) / 60
    print(f"{name}: trained in {minutes:.1f} min -> {keep / 'weights' / 'best.pt'}")
    return keep / "weights" / "best.pt", round(minutes, 1)

def evaluate(weights, tag, images_dir, imgsz, preprocess=None):
    # images_dir: where E.predict finds each val frame by stem; preprocess: 'module:function' applied before predict
    out = WORK / "predictions" / f"{tag}_val.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink(); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(weights, val_rows, images_dir, out, imgsz=imgsz, device=DEVICE, preprocess=preprocess)
    ev = E.Evaluation(val_rows, E.load_predictions(out), conditions)
    thr = ev.choose_threshold("f1")
    rep = ev.report(thr, bootstrap=1000)
    rep.update(model=tag, weights=str(weights), images=str(images_dir), preprocess=preprocess, imgsz=imgsz,
               threshold_rule="F1-optimal on validation", split="val",
               canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"])
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / f"{tag}_val.json").write_text(json.dumps(rep, indent=2))
    o, op = rep["overall"], rep["overall"]["operating_point"]
    ci = rep["bootstrap_95ci"]["ap50_95"]
    print(f"{tag}: AP50-95 {o['ap50_95']:.3f} (95% CI {ci['low']:.3f}-{ci['high']:.3f}) | AP50 {o['ap50']:.3f} | "
          f"recall@0.5FPPI {o['recall@0.5fppi']:.3f} | at conf {thr:.2f}: P {op['precision'] or 0:.3f} "
          f"R {op['recall'] or 0:.3f} FP/neg-img {op['fp_per_negative_image'] or 0:.2f}")
    return ev, rep

def xyxy_px(r):
    W_, H_ = r["width"], r["height"]
    return [((x - w / 2) * W_, (y - h / 2) * H_, (x + w / 2) * W_, (y + h / 2) * H_) for x, y, w, h in r["boxes"]]

def tile(img, w, h, text=None):
    t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if text:
        cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return t

def contact_sheet(tiles, cols, name):   # written to scratch and shown inline; not part of the saved output
    if not tiles:
        print("nothing to show for", name); return
    from IPython.display import Image as Show, display
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[i:i + cols] + [blank] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
    path = SCRATCH / "sheets" / name
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    display(Show(filename=str(path), width=1200))

def link_folder(name, paths):
    d = SCRATCH / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for rid, p in paths.items():
        (d / f"{rid}{Path(p).suffix}").symlink_to(Path(p).resolve())
    return d

(WORK / "reports").mkdir(parents=True, exist_ok=True)
label_text = lambda rid: (LABELS / f"{rid}.txt").read_text()
raw_items = lambda rows: [(by_stem[r["id"]], label_text(r["id"]), r["id"]) for r in rows]
RAW_VAL = link_folder("raw_val", {r["id"]: by_stem[r["id"]] for r in val_rows})   # only raw frames, by stem
""")

md("""## 5. Preprocessing functions (arms `clahe`, `gray`)
Written to a module so the evaluator can import the *same* function (`preprocess="lobster_preprocess:clahe_bgr"`):
training frames are made with it offline, val frames are passed through it at scoring time. Both keep the black
housing border pixels unchanged and keep the frame size, so the boxes stay valid.""")
code(r'''
%%writefile "{SCRATCH}/lobster_preprocess.py"
"""Classical preprocessing for the lobster screening notebook. BGR uint8 in, BGR uint8 of the same shape out."""
import cv2
import numpy as np

CLAHE_CLIP, CLAHE_GRID = 2.0, 8
GRAY_LOW_PERCENTILE, GRAY_HIGH_PERCENTILE = 1, 99
GRAY_CLAHE_CLIP, GRAY_CLAHE_GRID, GRAY_CLAHE_MIX = 1.5, 8, 0.5
BLACK_THRESHOLD = 8


def scene_mask(bgr):
    """True inside the scene; False for the black housing border connected to the frame edge."""
    dark = (bgr.max(axis=2) <= BLACK_THRESHOLD).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    edges = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    return ~np.isin(labels, edges[edges != 0])


def clahe_bgr(bgr):
    """CLAHE on CIELAB lightness only; colour channels untouched; border pixels restored."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_GRID, CLAHE_GRID))
    lab[..., 0] = clahe.apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    mask = scene_mask(bgr)
    out[~mask] = bgr[~mask]
    return out


def gray_bgr(bgr):
    """Strongest-channel grayscale (kaggle/build_grayscale_notebook.py, CHANNEL='auto'), on BGR input."""
    mask = scene_mask(bgr)
    if not mask.any():
        return bgr.copy()
    rgb = bgr[..., ::-1]
    channel = int(np.argmax(rgb[mask].mean(axis=0)))          # highest-mean RGB channel, RGB-order tie break
    mono = rgb[..., channel].astype(np.float32)
    if float(np.ptp(mono[mask])) == 0:
        out = np.repeat(rgb[..., channel, None], 3, axis=2)
    else:
        lo, hi = np.percentile(mono[mask], [GRAY_LOW_PERCENTILE, GRAY_HIGH_PERCENTILE])
        stretched = np.rint(np.clip((mono - lo) / max(float(hi - lo), 1), 0, 1) * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=GRAY_CLAHE_CLIP, tileGridSize=(GRAY_CLAHE_GRID, GRAY_CLAHE_GRID))
        enhanced = np.rint((1 - GRAY_CLAHE_MIX) * stretched + GRAY_CLAHE_MIX * clahe.apply(stretched)).astype(np.uint8)
        out = np.repeat(enhanced[..., None], 3, axis=2)
    out = np.ascontiguousarray(out)
    out[~mask] = bgr[~mask]
    return out
''')
code(r"""
sys.path.insert(0, str(SCRATCH))
import importlib, lobster_preprocess as PP
importlib.reload(PP)
PP.CLAHE_CLIP, PP.CLAHE_GRID = CLAHE_CLIP, CLAHE_GRID
PP.GRAY_LOW_PERCENTILE, PP.GRAY_HIGH_PERCENTILE = GRAY_LOW_PERCENTILE, GRAY_HIGH_PERCENTILE
PP.GRAY_CLAHE_CLIP, PP.GRAY_CLAHE_GRID, PP.GRAY_CLAHE_MIX = GRAY_CLAHE_CLIP, GRAY_CLAHE_GRID, GRAY_CLAHE_MIX
PP.BLACK_THRESHOLD = BLACK_THRESHOLD
# E.predict imports the module by name in this kernel, so it sees these settings too
PREPROCESS = {"clahe": "lobster_preprocess:clahe_bgr", "gray": "lobster_preprocess:gray_bgr"}

def build_processed(arm, rows, split):
    # Frames for a preprocessing arm, made with the same function the evaluator applies to val frames
    fn = getattr(PP, PREPROCESS[arm].split(":")[1])
    out_dir = SCRATCH / "processed" / arm / split
    shutil.rmtree(out_dir, ignore_errors=True); out_dir.mkdir(parents=True)
    t0, items = time.time(), []
    for r in rows:
        raw = cv2.imread(str(by_stem[r["id"]]))
        if raw is None or raw.shape[:2] != (r["height"], r["width"]):
            raise ValueError(f"{r['id']}: cannot read, or size differs from canonical-v2")
        out = fn(raw)
        assert out.shape == raw.shape and out.dtype == np.uint8
        p = out_dir / f"{r['id']}.png"
        cv2.imwrite(str(p), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        items.append((p, label_text(r["id"]), r["id"]))
    print(f"{arm}: {len(items)} {split} frames in {(time.time() - t0) / 60:.1f} min")
    return items

# Visual check: 6 val frames, raw | clahe | gray
tiles = []
for r in random.Random(SEED).sample(val_rows, min(6, len(val_rows))):
    raw = cv2.imread(str(by_stem[r["id"]]))
    for name, im in (("raw " + r["group"], raw), ("clahe", PP.clahe_bgr(raw)), ("gray", PP.gray_bgr(raw))):
        im = im.copy()
        for x1, y1, x2, y2 in xyxy_px(r):
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
        tiles.append(tile(im, 480, 270, name))
contact_sheet(tiles, 3, "preprocess_examples.jpg")
t0 = time.time(); _ = PP.clahe_bgr(raw); t1 = time.time(); _ = PP.gray_bgr(raw); t2 = time.time()
print(f"speed per frame: clahe {1000 * (t1 - t0):.0f} ms, gray {1000 * (t2 - t1):.0f} ms")
""")

md("""## 6. Arm `diffaug`: the diffusion frames as extra training images
The DM_underwater frames are taken from the attached diffusion run only if its manifest matches the pinned commit
and checkpoint and every train frame's raw md5 matches the raw file attached here. Only **train** frames are used;
val is scored on raw frames, as for the baseline.""")
code(r"""
dm_items = []
if "diffaug" in RUN_ARMS:
    hits = sorted(INPUT.rglob("diffusion_enhanced/manifest.json"))
    if not hits:
        raise SystemExit("diffaug needs the diffusion run attached (Add Input -> notebookf331b4e516 output).")
    man = json.loads(hits[0].read_text())
    assert man["repo_commit"] == DM_COMMIT and man["weights_sha256"] == DM_SHA256, "diffusion frames from other settings"
    bad, t0 = [], time.time()
    for r in train_rows:
        m, p = man["images"].get(r["id"]), hits[0].parent / f"{r['id']}.png"
        if m is None or not p.exists() or m["raw_md5"] != hashlib.md5(by_stem[r["id"]].read_bytes()).hexdigest():
            bad.append(r["id"]); continue
        dm_items.append((p, label_text(r["id"]), f"{r['id']}__dm"))
    if bad and not SMOKE_TEST:
        raise SystemExit(f"{len(bad)} train frames missing or not matching their raw file, e.g. {bad[:3]}")
    print(f"diffaug: {len(dm_items)} enhanced train frames verified in {(time.time() - t0) / 60:.1f} min "
          f"({len(bad)} skipped)")
""")

md("""## 7. Train and evaluate each arm
Arms run cheapest first. After each arm its report is written and `lobster_results.zip` is rebuilt, so a run cut
short by the Kaggle time limit still returns the finished arms.""")
code(r"""
import platform, zipfile
evals, arm_info = {}, {}

def package():
    (WORK / "run_info.json").write_text(json.dumps(dict(
        experiment="preprocessing_screen_v1", smoke_test=SMOKE_TEST, model=MODEL, imgsz=IMGSZ, epochs=EPOCHS,
        patience=PATIENCE, batch=BATCH, seed=SEED, baseline_weights=BASELINE_WEIGHTS, run_arms=RUN_ARMS,
        arm_model=ARM_MODEL, arm_imgsz=ARM_IMGSZ, arms=arm_info,
        clahe=dict(clip=CLAHE_CLIP, grid=CLAHE_GRID),
        gray=dict(low=GRAY_LOW_PERCENTILE, high=GRAY_HIGH_PERCENTILE, clip=GRAY_CLAHE_CLIP, grid=GRAY_CLAHE_GRID,
                  mix=GRAY_CLAHE_MIX, black=BLACK_THRESHOLD),
        ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"]), indent=2, default=str))
    shutil.copy2(SCRATCH / "lobster_preprocess.py", WORK / "lobster_preprocess.py")
    with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in [WORK / "run_info.json", WORK / "lobster_preprocess.py", *WORK.glob("reports/*"),
                  *WORK.glob("predictions/*"), *WORK.glob("runs/*/weights/best.pt"), *WORK.glob("runs/*/results.csv"),
                  *WORK.glob("runs/*/args.yaml"), *WORK.glob("runs/*/results.png")]:
            if p.is_file():
                z.write(p, p.relative_to(WORK))

def compare(b):
    cmp = E.compare({"holdout": [evals["baseline"]]}, {"holdout": [evals[b]]}, n=2000)
    cmp.update(a="baseline", b=b, split="val", seeds=1, note="single seed screening; confirm with folds/seeds")
    (WORK / "reports" / f"comparison_{b}_vs_baseline_val.json").write_text(json.dumps(cmp, indent=2))
    c = cmp["ap50_95"]
    print(f"{b} vs baseline: AP50-95 {c['a']:.3f} -> {c['b']:.3f} ({c['diff']:+.3f}, 95% CI {c['ci_low']:+.3f} to "
          f"{c['ci_high']:+.3f}, P(better) {c['prob_b_better']:.2f})")

for arm in RUN_ARMS:
    print(f"\n=== {arm}")
    model, imgsz = ARM_MODEL.get(arm, MODEL), ARM_IMGSZ.get(arm, IMGSZ)
    images_dir, preprocess, info = RAW_VAL, None, dict(model=model, imgsz=imgsz)
    if arm == "baseline":
        if BASELINE_WEIGHTS == "find":
            hits = sorted(INPUT.rglob("runs/baseline/weights/best.pt"))
            assert hits, "BASELINE_WEIGHTS='find' but no runs/baseline/weights/best.pt under the inputs"
            w = hits[0]; print("baseline weights:", w)
        elif BASELINE_WEIGHTS:
            w = Path(BASELINE_WEIGHTS)
        else:
            w, info["train_minutes"] = train(arm, make_view(arm, raw_items(train_rows), raw_items(val_rows)), model, imgsz)
        info.update(train_images=len(train_rows), images="raw")
    elif arm in PREPROCESS:
        items = build_processed(arm, train_rows, "train")
        val_items = build_processed(arm, val_rows, "val")   # Ultralytics' own per-epoch val sees processed frames too
        w, info["train_minutes"] = train(arm, make_view(arm, items, val_items), model, imgsz)
        preprocess = PREPROCESS[arm]
        info.update(train_images=len(items), images=arm, preprocess=preprocess)
    elif arm == "diffaug":
        items = raw_items(train_rows) + dm_items
        w, info["train_minutes"] = train(arm, make_view(arm, items, raw_items(val_rows)), model, imgsz)
        info.update(train_images=len(items), raw=len(train_rows), dm_copies=len(dm_items), images="raw (scored)")
    elif arm in ("img1280", "yolo11s"):
        w, info["train_minutes"] = train(arm, make_view(arm, raw_items(train_rows), raw_items(val_rows)), model, imgsz)
        info.update(train_images=len(train_rows), images="raw")
    else:
        raise ValueError(f"unknown arm {arm}")
    info["weights"] = str(w)
    arm_info[arm] = info
    evals[arm] = evaluate(w, arm, images_dir, imgsz, preprocess)[0]
    if arm != "baseline" and "baseline" in evals:
        compare(arm)
    shutil.rmtree(SCRATCH / "processed", ignore_errors=True)      # free disk before the next arm
    shutil.rmtree(SCRATCH / "runs" / arm, ignore_errors=True)
    package()
""")

md("""## 8. Summary: every arm against the baseline (validation only)
Paired group bootstrap: deployments are resampled and the *same* resample is applied to both models. An arm is
better on this validation set only if the 95% interval for its difference is entirely above 0. Per-condition slices
go to `reports/slices_val.csv`. **Holdout val has no red-lit frames.**""")
code(r"""
import csv
rows_out = []
for b in [a for a in evals if a != "baseline"]:
    cmp = json.loads((WORK / "reports" / f"comparison_{b}_vs_baseline_val.json").read_text())
    rep = json.loads((WORK / "reports" / f"{b}_val.json").read_text())
    rows_out.append(dict(arm=b, **{m: cmp[m] for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi")},
                         fp_neg=rep["overall"]["operating_point"]["fp_per_negative_image"],
                         groups=f"{cmp['groups_b_better']}/{len(cmp['per_group_ap50_95_diff'])}"))
base_fp = json.loads((WORK / "reports" / "baseline_val.json").read_text())["overall"]["operating_point"]["fp_per_negative_image"]
print(f"{'arm':9s} {'AP50-95':>8s} {'diff':>7s} {'95% CI':>17s} {'AP50':>6s} {'R@0.1':>6s} {'FP/neg':>6s} {'grp':>4s}")
print(f"{'baseline':9s} {evals['baseline'].summary()['ap50_95']:8.3f} {'':7s} {'':17s} "
      f"{evals['baseline'].summary()['ap50']:6.3f} {'':6s} {base_fp:6.2f}")
for r in rows_out:
    c = r["ap50_95"]
    print(f"{r['arm']:9s} {c['b']:8.3f} {c['diff']:+7.3f} {c['ci_low']:+.3f} to {c['ci_high']:+.3f} "
          f"{r['ap50']['b']:6.3f} {r['recall@0.1fppi']['b']:6.3f} {r['fp_neg'] or 0:6.2f} {r['groups']:>4s}")

preds = {a: E.load_predictions(WORK / "predictions" / f"{a}_val.jsonl") for a in evals}
slice_rows = []
for tag in ("all",) + E.TAGS:
    rows = val_rows if tag == "all" else [r for r in val_rows if tag in tags(r["id"])]
    if not rows:
        print(f"slice {tag}: no val frames" + (" -> needs the 5-fold CV" if tag == "red_lit" else ""))
        continue
    groups = len({r["group"] for r in rows})
    ev = {a: E.Evaluation(rows, preds[a], conditions) for a in evals}
    for a in evals:
        s = ev[a].summary()
        row = dict(arm=a, slice=tag, images=len(rows), groups=groups, gt_boxes=s["gt_boxes"], ap50_95=s["ap50_95"],
                   ap50=s["ap50"], recall_at_0_5fppi=s["recall@0.5fppi"])
        if a != "baseline" and "baseline" in ev and groups >= 2 and s["ap50_95"] is not None:
            c = E.compare({"h": [ev["baseline"]]}, {"h": [ev[a]]}, n=2000)["ap50_95"]
            row.update(ap50_95_diff=c["diff"], ci_low=c["ci_low"], ci_high=c["ci_high"], prob_better=c["prob_b_better"])
        slice_rows.append(row)
(WORK / "reports" / "slices_val.json").write_text(json.dumps(slice_rows, indent=2))
with open(WORK / "reports" / "slices_val.csv", "w", newline="") as f:
    cols = ["arm", "slice", "images", "groups", "gt_boxes", "ap50_95", "ap50", "recall_at_0_5fppi",
            "ap50_95_diff", "ci_low", "ci_high", "prob_better"]
    wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(slice_rows)
fmt = lambda v, f: "-" if v is None else format(v, f)
print(f"\n{'slice':13s} {'arm':9s} {'imgs':>5s} {'grp':>3s} {'AP50-95':>7s} {'diff':>7s}  95% CI")
for r in slice_rows:
    ci = f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}" if r.get("ci_low") is not None else ""
    print(f"{r['slice']:13s} {r['arm']:9s} {r['images']:5d} {r['groups']:3d} {fmt(r['ap50_95'], '.3f'):>7s} "
          f"{fmt(r.get('ap50_95_diff'), '+.3f'):>7s}  {ci}")
""")

md("## 9. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
package()
shutil.rmtree(SCRATCH, ignore_errors=True)   # processed frames, views, run folders, sheets
leftover = [str(q.relative_to(WORK)) for q in WORK.rglob("*") if q.suffix.lower() in (".png", ".jpg", ".jpeg")
            and q.name != "results.png"]
assert not leftover, f"image files left in the output: {leftover[:5]}"
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
out = Path(__file__).with_name("Lobster_Preprocessing_Screen.ipynb")
nbf.write(nb, out)
print("cells", len(cells), "->", out)
