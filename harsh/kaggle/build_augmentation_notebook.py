"""Builds Lobster_Augmentation_Training.ipynb (readable cells, no hidden code).

Experiment: do two training-time augmentation arms improve detection on our own human-labelled validation split
compared with the raw baseline? Designs from research/lobster_augmentation_2026-10-25/README.md ("Proposed designs").
Same recipe as the baseline in Lobster_PseudoLabel_Training.ipynb and Lobster_External_Data_Training.ipynb.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: do two augmentation arms help? (canonical-v2)

| Arm | Training data | Validation |
|---|---|---|
| `baseline` | our canonical-v2 train split, Ultralytics default augmentation | our val split (human labels) |
| `paste` | + up to 30% synthetic train images: human train boxes (plus context) pasted onto other *train* frames of the same deployment, else same site and year, else site, else condition | same |
| `water` | same images as `baseline`; on the fly, 30% of training images get extra water path of a random Jerlov type, 10% grayscale/channel swap | same |

All arms use the same model, recipe, seed and validation set. Designs and evidence:
`research/lobster_augmentation_2026-10-25/README.md` ("Proposed designs"). Pasting uses canonical-v2 **train** rows only;
val, test, excluded and unlabelled frames never enter it. The water transform runs on training batches only (checked
in section 6 and again when training starts). Each arm is compared with the baseline using the paired group bootstrap
from `underwater_lobster/evaluation.py`.

**Holdout val has no red-lit frames.** A red-lit effect (the main reason for the water arm's grayscale/channel swap)
cannot be measured here. It needs the 5-fold CV in `docs/EVALUATION.md`.

**Known confound:** `paste` trains on ~43% more images per epoch than `baseline` at the same epoch budget.

**Inputs to attach (Add Input):**
1. `lobster-kit` (canonical-v2 labels + evaluator), as for the pseudo-label notebook.
2. The original images (Set 100 + Set 2000), as for the pseudo-label notebook.

Then **GPU T4**, Internet on,
**Save Version → Save & Run All**. Download `lobster_results.zip`.

**Output holds results only:** synthetic images, dataset views, Ultralytics run folders (including its augmented
`train_batch*.jpg` mosaics), contact sheets and downloaded weights live in a scratch folder (`/tmp`) that Kaggle does
not save. The contact sheets are shown inline in this notebook. `/kaggle/working` gets reports, predictions, each arm's
`best.pt`, `results.csv`, `args.yaml`, `results.png`, `run_info.json` and `lobster_results.zip`.

**Time (measured 25 Oct 2026, T4):** ~15 min to fetch the inputs, ~25 s per baseline epoch (~35 s for `paste`), so
about 30–45 min per model. To reuse an earlier baseline, attach that run's output (Add Input → Notebook Output) and set
`BASELINE_WEIGHTS = "find"`; the baseline is then only re-scored, not retrained.
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
import os
from pathlib import Path

SMOKE_TEST   = os.environ.get("LOBSTER_SMOKE") == "1"   # True = tiny fast run (results meaningless)

MODEL        = "yolo11n.pt"   # identical recipe to the pseudo-label and external-data baselines
IMGSZ        = 960
EPOCHS       = 60
PATIENCE     = 20
BATCH        = 8
SEED         = 42

RUN_ARMS = ["baseline", "paste", "water"]
BASELINE_WEIGHTS = None       # earlier baseline best.pt (same recipe) to skip retraining: a path, or "find" to use the
                              # runs/baseline/weights/best.pt of an earlier run of this notebook attached as an input

# Arm "paste": offline context-matched box-crop pasting, built from canonical-v2 train rows only.
PASTE_SHARE    = 0.30         # cap on synthetic images as a share of the final train set
PASTE_PER_IMG  = (1, 3)       # pastes per synthetic image (uniform)
PASTE_MARGIN   = 0.10         # context kept around a box on each side, as a fraction of its width/height
PASTE_SCALE    = 0.10         # scale jitter +-10%; crops otherwise keep native pixel size (same camera geometry)
PASTE_FLIP     = 0.5          # horizontal flip probability
PASTE_BLEND    = "soft"       # "soft": cv2.seamlessClone colour match + context faded out over the margin (no hard
                              # edge); "poisson": hard-edged seamlessClone rectangle (Mahmood 2020); "feather": alpha only
PASTE_EXCLUDE_CROPS = ("06_HERR_02_CW_20200901", "06_HERR_11_CW_20200905", "06_HERR_12_BW_20200906")
                              # no crops from these: many boxed lobsters sit on the mesh bait bag (visual check 25 Oct)
PASTE_MIN_DETAIL = 1.15       # skip near-invisible lobsters: box detail (high-pass grey SD) below this looked
                              # featureless or smudge-like in a visual check of 3,164 crops (26 Oct); 0 = keep all
PASTE_MIN_POOL = 5            # use a match level only if it offers at least this many crops
PASTE_MAX_DLAB = 20           # reject a spot whose mean colour differs from the crop's by more (CIELAB, 8-bit units)
PASTE_TEXTURE  = (0.5, 2.0)   # keep a spot only if its sharpness (Laplacian SD) is within this ratio of the crop's
                              # (keeps crops off the camera rig, pole and bait plate, and gravel off smooth sand)
PASTE_CROP_FILTER = None      # optional fn(row, rect, box) -> bool to veto crops (used for other datasets); None = off
PASTE_KEEP_OUT = ()           # optional (x1, y1, x2, y2) zones, as fractions of the frame, never pasted on; () = none
PASTE_SPOT_FILTER = None      # optional fn(img, rect) -> bool to veto paste spots (used for other datasets); None = off
PASTE_LEVELS = ("group", "site_year", "site", "condition")   # match levels allowed, best first
PASTE_MAX_DCHROMA = None      # optional cap on the hue gap (a, b distance in CIELAB) between crop and spot; None = off

# Arm "water": I' = I*t + B*(1-t), t = N_lambda^d (UWCNN Table 1), applied to training batches only.
WATER_P        = 0.3          # probability per training image (applied per image, before mosaic)
WATER_DEPTH    = (0.5, 5.0)   # extra water path d in metres, uniform
WATER_MIN_T    = 0.30         # cap d per water type so mean transmission stays >= this; 0 = no cap
WATER_P_MONO   = 0.1          # probability of grayscale or a channel permutation (half each)

INPUT = Path(os.environ.get("LOBSTER_INPUT", "/kaggle/input"))
WORK  = Path(os.environ.get("LOBSTER_WORK", "/kaggle/working"))       # saved output: results only
SCRATCH = Path(os.environ.get("LOBSTER_SCRATCH", "/tmp/lobster_scratch"))  # not saved: views, synthetic images, runs
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(SCRATCH)   # Ultralytics downloads (yolo11n.pt, AMP-check weights) land here, not in the saved output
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
Same checks as the other notebooks: images are found by file name; the same name with different content, or images
that look enhanced rather than raw, stop the run.""")
code(r"""
import json, hashlib, random, shutil, time
from collections import Counter
from functools import lru_cache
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
    if "lobster_kit" in Path(dirpath).parts:
        dirnames[:] = []; continue
    for f in sorted(files):
        p = Path(dirpath) / f
        if p.suffix.lower() in IMG_EXT:
            all_paths.setdefault(p.stem, []).append(p)
            by_stem.setdefault(p.stem, p)
canon_ids = {r["id"] for r in records}   # other files (e.g. plots in an attached earlier run) are ignored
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
if SMOKE_TEST:   # keep some empty frames so every paste branch runs
    rnd = random.Random(0)
    neg, pos = [r for r in train_rows if not r["boxes"]], [r for r in train_rows if r["boxes"]]
    rnd.shuffle(neg); rnd.shuffle(pos); rnd.shuffle(val_rows)
    train_rows, val_rows = neg[:16] + pos[:48 - min(16, len(neg))], val_rows[:24]
    EPOCHS, PATIENCE, IMGSZ, BATCH = 2, 2, 320, 4
tags = lambda rid: set(conditions.get(rid, {}).get("tags", []))
status = Counter(r["label_status"] for r in train_rows)
print(f"train {len(train_rows)} {dict(status)} | val {len(val_rows)} | test (not used) {len(parts['test'])}")
print("red_lit frames: train", sum("red_lit" in tags(r["id"]) for r in train_rows),
      "| val", sum("red_lit" in tags(r["id"]) for r in val_rows), "(holdout val has none; red-lit needs the 5-fold CV)")
""")

md("## 4. Helpers")
code(r"""
def boxes_to_text(boxes):
    return "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes)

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

def train(name, yaml_path, trainer=None, callbacks=()):
    from ultralytics import YOLO
    t0 = time.time()
    model = YOLO(MODEL)
    for event, fn in callbacks:
        model.add_callback(event, fn)
    res = model.train(trainer=trainer, data=str(yaml_path), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ,
                      batch=BATCH, seed=SEED, deterministic=True, device=DEVICE, workers=4, cache="ram",
                      project=str(SCRATCH / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    run, keep = Path(res.save_dir), WORK / "runs" / name   # copy results only; batch mosaics stay in scratch
    (keep / "weights").mkdir(parents=True, exist_ok=True)
    for f in ("weights/best.pt", "results.csv", "args.yaml", "results.png"):
        if (run / f).exists():
            shutil.copy2(run / f, keep / f)
    print(f"{name}: trained in {(time.time()-t0)/60:.1f} min -> {keep / 'weights' / 'best.pt'}")
    return keep / "weights" / "best.pt"

def evaluate(weights, tag):
    out = WORK / "predictions" / f"{tag}_val.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink(); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(weights, val_rows, INPUT, out, imgsz=IMGSZ, device=DEVICE)   # reads raw files: no training transform
    ev = E.Evaluation(val_rows, E.load_predictions(out), conditions)
    thr = ev.choose_threshold("f1")
    rep = ev.report(thr, bootstrap=1000)
    rep.update(model=tag, weights=str(weights), threshold_rule="F1-optimal on validation", split="val",
               canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"])
    (WORK / "reports").mkdir(exist_ok=True)
    (WORK / "reports" / f"{tag}_val.json").write_text(json.dumps(rep, indent=2))
    o, op = rep["overall"], rep["overall"]["operating_point"]
    ci = rep["bootstrap_95ci"]["ap50_95"]
    print(f"{tag}: AP50-95 {o['ap50_95']:.3f} (95% CI {ci['low']:.3f}-{ci['high']:.3f}) | AP50 {o['ap50']:.3f} | "
          f"recall@0.5FPPI {o['recall@0.5fppi']:.3f} | at conf {thr:.2f}: P {op['precision'] or 0:.3f} "
          f"R {op['recall'] or 0:.3f} FP/neg-img {op['fp_per_negative_image'] or 0:.2f}")
    return ev, rep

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

(WORK / "reports").mkdir(parents=True, exist_ok=True)
rec_by_id = {r["id"]: r for r in records}
ours_train = [(by_stem[r["id"]], (LABELS / f"{r['id']}.txt").read_text(), r["id"]) for r in train_rows]
val_items  = [(by_stem[r["id"]], (LABELS / f"{r['id']}.txt").read_text(), r["id"]) for r in val_rows]
""")

md("""## 5. Arm `paste`: context-matched box-crop pasting (built offline)
- **Crops:** human train boxes plus `PASTE_MARGIN` context on each side, from `positive` frames (the 24
  `positive_incomplete` frames are known to hold unboxed lobsters and are skipped as crops and backgrounds). Boxes cut
  by the frame edge, and boxes whose context margin overlaps another box, are skipped (so a crop never carries a
  partial unboxed neighbour from a boxed frame). No crops from `PASTE_EXCLUDE_CROPS` (bait-bag deployments), and no
  near-invisible lobsters: a crop needs `PASTE_MIN_DETAIL` of fine detail inside its box (murky SUB6/MACK frames
  hold many boxes with no visible lobster; pasting those adds labels on featureless water).
- **Backgrounds:** every audit-confirmed empty train frame first, then labelled train frames in random order, each used
  once. A crop is placed only where it overlaps no existing box and no earlier paste, not on the black housing
  border, not where the spot's mean colour differs from the crop's by more than `PASTE_MAX_DLAB`, and not where the
  spot is much sharper or smoother than the crop's own surroundings (`PASTE_TEXTURE`). Together these keep crops off the
  bait pole, camera rig, ropes and bait bag, and keep gravel-textured crops off smooth sand.
- **Matching:** same deployment group first, then same site and year (e.g. the other September 2020 HERR
  deployments), then same site (second token of the group key), then the same condition (`dark` flag). Red-lit must match at every level. A level is used only if it offers `PASTE_MIN_POOL` crops; there is
  no random-background fallback (random backgrounds hurt in McEver 2022). The least-used crop in the pool goes first.
- **Each synthetic image:** 1–3 pastes, native size with ±10% scale jitter and horizontal flip. Blending (`soft`):
  `cv2.seamlessClone` matches the crop's colours to the spot, then the crop's own context fades out over the margin so
  no rectangle edge is left; the boxed lobster itself is kept at full strength. Label = the background's canonical-v2 boxes plus the pasted boxes. Saved as PNG like the originals.
- **Volume:** synthetic images ≤ `PASTE_SHARE` of the final train set.""")
code(r"""
site = lambda group: group.split("_")[1]
year = lambda group: group[-8:-4]   # group key ends with the 8-digit date

def xyxy_px(r):
    W_, H_ = r["width"], r["height"]
    return [((x - w / 2) * W_, (y - h / 2) * H_, (x + w / 2) * W_, (y + h / 2) * H_) for x, y, w, h in r["boxes"]]

def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

@lru_cache(maxsize=32)
def read_bgr(rid):   # shared, read-only: copy before drawing on it
    im = cv2.imread(str(by_stem[rid]))
    r = rec_by_id[rid]
    if im is None or im.shape[:2] != (r["height"], r["width"]):
        raise ValueError(f"{rid}: cannot read, or size differs from canonical-v2")
    return im

def box_detail(img, rect, box):
    # fine detail inside the lobster box: SD of (blur 1.2 - blur 6) grey levels; ~0.8 = featureless, >1 = visible
    x0, y0, x1, y1 = rect
    reg = cv2.GaussianBlur(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    hp = reg - cv2.GaussianBlur(reg, (0, 0), 6)
    bx1, by1, bx2, by2 = (int(round(v)) for v in box)
    return float(hp[max(0, by1):by2, max(0, bx1):bx2].std())

def blend(dst, patch, x, y, box):
    # box: the lobster box inside `patch`. Returns a new image; dst is not changed.
    h, w = patch.shape[:2]
    b = 3   # mask border; seamlessClone centres the mask's bounding box on `center`
    mask = np.zeros((h, w), np.uint8); mask[b:h - b, b:w - b] = 255
    if PASTE_BLEND == "feather":
        src, a = patch, cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), max(2.0, 0.04 * min(h, w)))
    else:
        cloned = cv2.seamlessClone(patch, dst, mask, (x + b + (w - 2 * b) // 2, y + b + (h - 2 * b) // 2), cv2.NORMAL_CLONE)
        if PASTE_BLEND == "poisson":
            return cloned
        # soft: full strength on the box, Gaussian fade with distance from it, ~0 at the crop edge (rounded corners)
        src = cloned[y:y + h, x:x + w]
        inside = np.zeros((h, w), np.uint8)
        bx1, by1, bx2, by2 = (int(round(v)) for v in box)
        inside[max(0, by1):by2, max(0, bx1):bx2] = 1
        fade = max(2.0, min(bx1, by1, w - bx2, h - by2))
        a = np.exp(-(cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5) / (0.5 * fade)) ** 2)
    out = dst.copy()
    out[y:y + h, x:x + w] = (a[..., None] * src + (1 - a[..., None]) * dst[y:y + h, x:x + w]).round().astype(np.uint8)
    return out

def build_paste(rows):
    rng = random.Random(SEED)
    train_ids = {r["id"] for r in rows}
    crops, skipped, rejected = [], Counter(), Counter()
    mean_lab = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(0)
    sharpness = lambda im: float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_32F).std())
    for r in rows:
        if r["label_status"] != "positive" or r["group"] in PASTE_EXCLUDE_CROPS:
            continue
        bx, t = xyxy_px(r), tags(r["id"])
        for k, (x1, y1, x2, y2) in enumerate(bx):
            if x1 < 2 or y1 < 2 or x2 > r["width"] - 2 or y2 > r["height"] - 2:
                skipped["crop: box cut by frame edge"] += 1; continue
            mx, my = PASTE_MARGIN * (x2 - x1), PASTE_MARGIN * (y2 - y1)
            rect = (max(0, int(x1 - mx)), max(0, int(y1 - my)),
                    min(r["width"], int(np.ceil(x2 + mx))), min(r["height"], int(np.ceil(y2 + my))))
            if any(overlaps(rect, o) for j, o in enumerate(bx) if j != k):
                skipped["crop: another box inside the margin"] += 1; continue
            box = (x1 - rect[0], y1 - rect[1], x2 - rect[0], y2 - rect[1])
            detail = box_detail(read_bgr(r["id"]), rect, box) if PASTE_MIN_DETAIL else None
            if PASTE_MIN_DETAIL and detail < PASTE_MIN_DETAIL:
                skipped["crop: lobster near-invisible (low detail)"] += 1; continue
            if PASTE_CROP_FILTER and not PASTE_CROP_FILTER(r, rect, box):
                skipped["crop: rejected by PASTE_CROP_FILTER"] += 1; continue
            crops.append(dict(id=r["id"], k=k, group=r["group"], site=site(r["group"]), red="red_lit" in t,
                              dark="dark" in t, rect=rect, box=box, detail=detail))
    pools = {}
    for i, c in enumerate(crops):
        for key in (("group", c["group"], c["red"]), ("site_year", c["site"], year(c["group"]), c["red"]),
                    ("site", c["site"], c["red"]), ("condition", c["red"], c["dark"])):
            pools.setdefault(key, []).append(i)

    def levels(r):   # qualifying match levels for background r, best first
        t = tags(r["id"]); red, dark = "red_lit" in t, "dark" in t
        out = []
        for key in (("group", r["group"], red), ("site_year", site(r["group"]), year(r["group"]), red),
                    ("site", site(r["group"]), red), ("condition", red, dark)):
            pool = [i for i in pools.get(key, []) if crops[i]["id"] != r["id"]]
            if key[0] in PASTE_LEVELS and len(pool) >= PASTE_MIN_POOL:
                out.append((key[0], pool))
        return out

    def try_paste(img, occupied, pool, uses):
        H_, W_ = img.shape[:2]
        for i in sorted(pool, key=lambda i: (uses[i], rng.random()))[:10]:
            c = crops[i]; x0, y0, x1, y1 = c["rect"]
            s = rng.uniform(1 - PASTE_SCALE, 1 + PASTE_SCALE)
            w, h = max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s))
            if w > W_ - 8 or h > H_ - 8:
                continue
            patch = cv2.resize(read_bgr(c["id"])[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)
            sx, sy = w / (x1 - x0), h / (y1 - y0)
            bx1, by1, bx2, by2 = c["box"][0] * sx, c["box"][1] * sy, c["box"][2] * sx, c["box"][3] * sy
            flip = rng.random() < PASTE_FLIP
            if flip:
                patch = np.ascontiguousarray(patch[:, ::-1]); bx1, bx2 = w - bx2, w - bx1
            lab, tex = mean_lab(patch), max(sharpness(patch), 1e-3)
            for _ in range(30):
                x, y = rng.randint(3, W_ - w - 3), rng.randint(3, H_ - h - 3)
                rect = (x, y, x + w, y + h)
                if any(overlaps(rect, o) for o in occupied):
                    rejected["overlap"] += 1; continue
                if (img[y:y + h, x:x + w].max(2) < 16).mean() > 0.05:
                    rejected["black border"] += 1; continue
                spot_lab = mean_lab(img[y:y + h, x:x + w])
                dlab = float(np.linalg.norm(spot_lab - lab))
                if dlab > PASTE_MAX_DLAB:
                    rejected["colour mismatch"] += 1; continue
                if PASTE_MAX_DCHROMA and float(np.linalg.norm(spot_lab[1:] - lab[1:])) > PASTE_MAX_DCHROMA:
                    rejected["hue mismatch"] += 1; continue
                tex_ratio = sharpness(img[y:y + h, x:x + w]) / tex
                if not PASTE_TEXTURE[0] <= tex_ratio <= PASTE_TEXTURE[1]:
                    rejected["texture mismatch"] += 1; continue
                if PASTE_SPOT_FILTER and not PASTE_SPOT_FILTER(img, rect):
                    rejected["spot filter"] += 1; continue
                uses[i] += 1
                occupied.append(rect)
                return blend(img, patch, x, y, (bx1, by1, bx2, by2)), dict(crop=c["id"], box_index=c["k"], crop_group=c["group"],
                                                     crop_detail=c["detail"] and round(c["detail"], 2),
                                                     scale=round(s, 3), flip=flip, dlab=round(dlab, 1),
                                                     texture_ratio=round(tex_ratio, 2), crop_rect=list(rect),
                                                     box_xyxy=[round(v, 1) for v in (x + bx1, y + by1, x + bx2, y + by2)])
        return img, None

    n_target = int(PASTE_SHARE * len(rows) / (1 - PASTE_SHARE))
    empty = [r for r in rows if r["label_status"] == "audit_negative"]
    labelled = [r for r in rows if r["label_status"] == "positive"]
    rng.shuffle(empty); rng.shuffle(labelled)
    out_dir = (SCRATCH / "synthetic_paste").resolve()
    shutil.rmtree(out_dir, ignore_errors=True); out_dir.mkdir(parents=True)
    items, manifest, uses = [], [], Counter()
    for r in empty + labelled:
        if len(items) >= n_target:
            break
        qual = levels(r)
        if not qual:
            skipped["background: no matching crop pool"] += 1; continue
        img, occupied, pastes = read_bgr(r["id"]).copy(), list(xyxy_px(r)), []
        occupied += [(a * r["width"], b * r["height"], c * r["width"], d * r["height"]) for a, b, c, d in PASTE_KEEP_OUT]
        for _ in range(rng.randint(*PASTE_PER_IMG)):
            for level, pool in qual:
                img, p = try_paste(img, occupied, pool, uses)
                if p:
                    pastes.append(dict(p, level=level)); break
        if not pastes:
            skipped["background: no free space"] += 1; continue
        name = f"paste_{len(items):04d}__{r['id']}"
        cv2.imwrite(str(out_dir / f"{name}.png"), img)
        W_, H_ = r["width"], r["height"]
        new = [((a + c) / 2 / W_, (b + d) / 2 / H_, (c - a) / W_, (d - b) / H_) for a, b, c, d in (p["box_xyxy"] for p in pastes)]
        items.append((out_dir / f"{name}.png", boxes_to_text(r["boxes"] + new), name))
        manifest.append(dict(image=name, background=r["id"], background_status=r["label_status"], group=r["group"],
                             original_boxes=len(r["boxes"]), pastes=pastes))
    used = {m["background"] for m in manifest} | {p["crop"] for m in manifest for p in m["pastes"]}
    assert used <= train_ids, "paste used a non-train frame"
    assert not used & {r["id"] for r in C.load(CANON) if r["split"] != "train"}, "paste used a val/test frame"
    share = len(items) / (len(rows) + len(items))
    assert share <= PASTE_SHARE + 1e-9, share
    info = dict(synthetic_images=len(items), target=n_target, synthetic_share=round(share, 4),
                crops_available=len(crops), crops_used=len([u for u in uses.values() if u]),
                max_uses_per_crop=max(uses.values(), default=0),
                pastes=sum(len(m["pastes"]) for m in manifest),
                pastes_by_level=dict(Counter(p["level"] for m in manifest for p in m["pastes"])),
                backgrounds=dict(Counter(m["background_status"] for m in manifest)),
                synthetic_by_group=dict(sorted(Counter(m["group"] for m in manifest).items())),
                median_dlab=round(float(np.median([p["dlab"] for m in manifest for p in m["pastes"]] or [0])), 1),
                skipped=dict(skipped), placement_attempts_rejected=dict(rejected), blend=PASTE_BLEND,
                excluded_crop_groups=list(PASTE_EXCLUDE_CROPS))
    return items, manifest, info

paste_items, paste_info = [], None
if "paste" in RUN_ARMS:
    t0 = time.time()
    paste_items, paste_manifest, paste_info = build_paste(train_rows)
    (WORK / "reports" / "paste_manifest.json").write_text(json.dumps(dict(info=paste_info, images=paste_manifest), indent=1))
    print(f"paste: built in {(time.time()-t0)/60:.1f} min\n" + json.dumps(paste_info, indent=1))
""")

md("""**Visual check before training.** First sheet: 12 random synthetic train images, original boxes white, pasted boxes
magenta with their match level. Second sheet: close-ups of their pasted lobsters to judge blending. Look at both; if the blending looks wrong, change `PASTE_BLEND` before spending GPU time.

Known limitation (CPU checks, 25 Oct): box-seeded GrabCut was tried for lobster-shaped masks and failed on these
low-contrast frames, so crops keep a faded rim of their own seabed.""")
code(r"""
if paste_items:
    tiles, zooms = [], []
    sample = random.Random(SEED).sample(list(zip(paste_items, paste_manifest)), min(12, len(paste_items)))
    for (path, _, name), m in sample:
        im = cv2.imread(str(path))
        clean = im.copy()
        for x1, y1, x2, y2 in xyxy_px(rec_by_id[m["background"]]):
            cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 2)
        for p in m["pastes"]:
            x1, y1, x2, y2 = map(int, p["box_xyxy"])
            cx, cy, half = (x1 + x2) // 2, (y1 + y2) // 2, int(0.8 * max(x2 - x1, y2 - y1))
            z = clean[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
            if len(zooms) < 24 and z.size:
                zooms.append(tile(z, 256, 256, p["level"]))
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(im, p["level"], (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 3)
        tiles.append(tile(im, 640, 360, f"{m['group']} ({m['background_status']})"))
    contact_sheet(tiles, 4, "paste_examples.jpg")
    contact_sheet(zooms, 6, "paste_zooms.jpg")
""")

md("""## 6. Arm `water`: water-type colour augmentation (training batches only)
The transform lives in a small module written by the next cell, so DataLoader worker processes can import it.
`I' = I·t + B·(1−t)` with `t = N_λ^d` per channel, `N_λ` from UWCNN Table 1 (Li, Anwar & Porikli 2020) for 10 Jerlov
types, `d ~ U(0.5, 5)` m. Veiling light `B` is the background colour of a random train frame (median colour outside
the boxes and the black border). It is applied per image before mosaic, then Ultralytics' default augmentation
runs as in the baseline.

**Deviation from the design, on purpose:** for the turbid coastal types the full 5 m path turns a frame into a flat
colour (type 9 at 5 m keeps < 2% of the scene), which leaves a labelled lobster invisible. In the CPU smoke test a
floor of 0.15 still flattened a dim red-lit frame completely (type 5, 4.8 m). `WATER_MIN_T` caps `d` per type so the
mean transmission stays ≥ 0.30 (types 3, 5, 7 and 9; caps printed below). Set it to 0 for the literal design.

Honest limitation: our frames are already underwater, so this simulates *extra* water path, not image formation.""")
code(r'''
%%writefile "{SCRATCH}/lobster_water_aug.py"
"""Water-type colour augmentation for Ultralytics training batches (written by Lobster_Augmentation_Training)."""
import random

import cv2
import numpy as np
from ultralytics.data.dataset import YOLODataset

# UWCNN (Li, Anwar & Porikli 2020, Pattern Recognit. 98:107038) Table 1: per-metre ratio N_lambda for 10 Jerlov
# water types, in OpenCV channel order (blue, green, red).
JERLOV = {
    "I": (0.982, 0.961, 0.805), "IA": (0.975, 0.955, 0.804), "IB": (0.968, 0.950, 0.830),
    "II": (0.940, 0.925, 0.800), "III": (0.890, 0.885, 0.750),
    "1": (0.875, 0.885, 0.750), "3": (0.800, 0.820, 0.710), "5": (0.670, 0.730, 0.670),
    "7": (0.500, 0.610, 0.620), "9": (0.290, 0.460, 0.550),
}
PERMS = [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


class WaterAug:
    """I' = I*t + B*(1-t), t = N^d; then grayscale or a channel permutation. Uses `random`, which Ultralytics
    seeds in every DataLoader worker."""

    def __init__(self, veil_bgr, p=0.3, depth=(0.5, 5.0), min_mean_t=0.3, p_mono=0.1):
        self.veil = np.asarray(veil_bgr, np.float32).reshape(-1, 3)   # background colours in [0, 1]
        self.p, self.depth, self.p_mono = p, tuple(depth), p_mono
        grid = np.linspace(depth[0], depth[1], 451)
        self.d_max = {}
        for k, n in JERLOV.items():
            ok = grid[np.power(np.array(n)[None], grid[:, None]).mean(1) >= min_mean_t]
            self.d_max[k] = float(ok.max()) if len(ok) else float(depth[0])
        self.last = None   # description of the last call (for checks in the main process)

    def __call__(self, img):
        info = []
        if random.random() < self.p:
            k = random.choice(list(JERLOV))
            d = random.uniform(self.depth[0], self.d_max[k])
            t = np.power(np.array(JERLOV[k], np.float32), d)
            b = self.veil[random.randrange(len(self.veil))]
            img = (img.astype(np.float32) * t + 255.0 * b * (1.0 - t)).round().clip(0, 255).astype(np.uint8)
            info.append(f"type {k} d {d:.1f} m")
        if random.random() < self.p_mono:
            if random.random() < 0.5:
                img = np.repeat(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
                info.append("gray")
            else:
                perm = random.choice(PERMS)
                img = np.ascontiguousarray(img[..., perm])
                info.append(f"channels {perm}")
        self.last = ", ".join(info) or "unchanged"
        return img   # a new array whenever changed: the RAM image cache is never written


class WaterYOLODataset(YOLODataset):
    """YOLODataset that passes each loaded image (before mosaic) through `water`, only when augmenting."""

    water = None

    def get_image_and_label(self, index):
        label = super().get_image_and_label(index)
        if self.augment and self.water is not None:
            label["img"] = self.water(label["img"])
        return label


def attach(dataset, mode, water):
    """Give the train dataset the water transform; any other mode is returned untouched."""
    if mode != "train":
        return dataset
    if type(dataset) is not YOLODataset:
        raise TypeError(f"expected a YOLODataset, got {type(dataset).__name__}")
    dataset.__class__ = WaterYOLODataset
    dataset.water = water
    return dataset
''')
code(r"""
sys.path.insert(0, str(SCRATCH))
import importlib, lobster_water_aug as W
importlib.reload(W)
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionTrainer

class WaterTrainer(DetectionTrainer):
    water = None   # a W.WaterAug, set before training
    def build_dataset(self, img_path, mode="train", batch=None):
        return W.attach(super().build_dataset(img_path, mode, batch), mode, self.water)

water_guard_log = {}
def water_guard(trainer):   # runs once the train and val loaders exist, before the first epoch
    tr, va = trainer.train_loader.dataset, trainer.test_loader.dataset
    water_guard_log.update(train=type(tr).__name__, train_augment=tr.augment, val=type(va).__name__,
                           val_augment=va.augment)
    if not (isinstance(tr, W.WaterYOLODataset) and tr.augment and tr.water is not None) \
            or isinstance(va, W.WaterYOLODataset) or va.augment:
        raise RuntimeError(f"water augmentation wiring is wrong: {water_guard_log}")
    print("water guard OK:", water_guard_log)

def background_colour(r):
    im = cv2.imread(str(by_stem[r["id"]]), cv2.IMREAD_REDUCED_COLOR_4)
    h, w = im.shape[:2]
    keep = im.max(2) >= 16                     # drop the black housing border
    for x, y, bw, bh in r["boxes"]:            # and the lobsters
        keep[max(0, int((y - bh / 2) * h)):int((y + bh / 2) * h) + 1, max(0, int((x - bw / 2) * w)):int((x + bw / 2) * w) + 1] = False
    return np.median(im[keep], axis=0) / 255.0 if keep.any() else None

water_aug, water_info = None, None
if "water" in RUN_ARMS:
    veil = np.array([c for c in map(background_colour, train_rows) if c is not None])
    water_aug = W.WaterAug(veil, p=WATER_P, depth=WATER_DEPTH, min_mean_t=WATER_MIN_T, p_mono=WATER_P_MONO)
    water_info = dict(p=WATER_P, depth=WATER_DEPTH, min_mean_t=WATER_MIN_T, p_mono=WATER_P_MONO,
                      d_max_by_type=water_aug.d_max, veil_colours=len(veil),
                      veil_bgr_median=[round(float(v), 3) for v in np.median(veil, 0)])
    (WORK / "reports" / "water_veil_colours.json").write_text(json.dumps(veil.round(4).tolist()))
    print(json.dumps(water_info, indent=1))
""")

md("""**Check: the transform reaches training images only.** Datasets are built with the same calls
`WaterTrainer.build_dataset` makes. With the transform forced to p = 1: every validation image (raw load and full
validation pipeline) must be byte-identical to a plain Ultralytics dataset, even if the water dataset class were
attached to validation by mistake (it checks `augment`), while training images must change. Predictions for the
evaluator (`E.predict`) read the raw files directly, so they never meet this transform. `water_guard` repeats the
loader check when training starts. The sheet below shows 12 training images, raw beside augmented.""")
code(r"""
if water_aug is not None:
    water_yaml = make_view("water", ours_train, val_items)
    data = check_det_dataset(str(water_yaml))
    cfg = get_cfg(overrides=dict(model=MODEL, data=str(water_yaml), imgsz=IMGSZ, cache=False))
    plain = lambda mode: build_yolo_dataset(cfg, data[mode], BATCH, data, mode=mode, rect=mode == "val", stride=32)
    forced = W.WaterAug(veil, p=1.0, depth=WATER_DEPTH, min_mean_t=WATER_MIN_T, p_mono=0.25)
    tr_plain, va_plain = plain("train"), plain("val")
    tr_water, va_water = W.attach(plain("train"), "train", forced), W.attach(plain("val"), "val", forced)
    va_wrong = plain("val"); va_wrong.__class__ = W.WaterYOLODataset; va_wrong.water = forced
    assert type(tr_water) is W.WaterYOLODataset and type(va_water) is YOLODataset
    n_va, n_tr = min(40, len(va_plain)), min(40, len(tr_plain))
    raw_same = all(np.array_equal(va_plain.get_image_and_label(i)["img"], d.get_image_and_label(i)["img"])
                   for d in (va_water, va_wrong) for i in range(n_va))
    full_same = all(torch.equal(va_plain[i]["img"], d[i]["img"]) for d in (va_water, va_wrong) for i in range(min(8, n_va)))
    tr_changed = np.mean([not np.array_equal(tr_plain.get_image_and_label(i)["img"], tr_water.get_image_and_label(i)["img"])
                          for i in range(n_tr)])
    tr_real = W.attach(plain("train"), "train", water_aug)
    rr = random.Random(1)
    idx = [rr.randrange(len(tr_plain)) for _ in range(200)]
    real_rate = np.mean([not np.array_equal(tr_plain.get_image_and_label(i)["img"], tr_real.get_image_and_label(i)["img"])
                         for i in idx])
    print(f"val images identical to plain Ultralytics: raw load {raw_same}, full val pipeline {full_same} ({n_va} images)")
    print(f"train images changed with p=1: {tr_changed:.2f} | with the real settings: {real_rate:.2f} "
          f"(expected ~{1 - (1 - WATER_P) * (1 - WATER_P_MONO):.2f})")
    assert raw_same and full_same, "water augmentation reached validation images"
    assert tr_changed == 1.0, "water augmentation did not change training images"
    water_info.update(check_val_identical=True, check_train_changed_p1=float(tr_changed),
                      check_train_changed_rate=float(real_rate))

    pairs = []
    for i in random.Random(SEED).sample(range(len(tr_plain)), min(12, len(tr_plain))):
        raw = tr_plain.get_image_and_label(i)["img"].copy()
        aug = tr_water.get_image_and_label(i)["img"].copy()
        r = rec_by_id[Path(tr_plain.im_files[i]).stem]
        for im in (raw, aug):
            h, w = im.shape[:2]
            for x1, y1, x2, y2 in xyxy_px(r):
                cv2.rectangle(im, (int(x1 * w / r["width"]), int(y1 * h / r["height"])),
                              (int(x2 * w / r["width"]), int(y2 * h / r["height"])), (255, 255, 255), 1)
        pairs += [tile(raw, 480, 270, f"raw {r['group']}"), tile(aug, 480, 270, forced.last)]
    contact_sheet(pairs, 4, "water_examples.jpg")
    del tr_plain, va_plain, tr_water, va_water, va_wrong, tr_real
""")

md("""## 7. Train and evaluate each arm
The training log prints minutes per epoch.""")
code(r"""
evals, arm_info = {}, {}
for arm in RUN_ARMS:
    print(f"\n=== {arm}")
    if arm == "baseline":
        arm_info[arm] = dict(train_images=len(ours_train))
        if BASELINE_WEIGHTS == "find":
            hits = sorted(INPUT.rglob("runs/baseline/weights/best.pt"))
            assert hits, "BASELINE_WEIGHTS='find' but no runs/baseline/weights/best.pt under the inputs"
            print("baseline weights:", hits[0], f"({len(hits)} found)")
            w = hits[0]
        else:
            w = Path(BASELINE_WEIGHTS) if BASELINE_WEIGHTS else train(arm, make_view(arm, ours_train, val_items))
    elif arm == "paste":
        if not paste_items:
            print("paste: no synthetic images, skipped"); continue
        arm_info[arm] = dict(train_images=len(ours_train) + len(paste_items), real=len(ours_train), **paste_info)
        w = train(arm, make_view(arm, ours_train + paste_items, val_items))
    elif arm == "water":
        WaterTrainer.water = water_aug
        arm_info[arm] = dict(train_images=len(ours_train), **water_info)
        w = train(arm, make_view(arm, ours_train, val_items), trainer=WaterTrainer,
                  callbacks=[("on_pretrain_routine_end", water_guard)])
        arm_info[arm]["guard"] = dict(water_guard_log)
    else:
        raise ValueError(f"unknown arm {arm}")
    arm_info[arm]["weights"] = str(w)
    evals[arm] = evaluate(w, arm)[0]
""")

md("""## 8. Compare each arm with the baseline (validation only)
Paired group bootstrap: deployments are resampled and the *same* resample is applied to both models.
If the 95% interval for the difference (arm − baseline) is entirely above 0, the arm is better on this
validation set. One seed per model: treat it as a screening result. Before adopting an arm, confirm under the
pre-registered rule in `docs/EVALUATION.md` (5 folds, at least 2 seeds, no slice regression, FP per negative image
not rising).

Per-condition slices go to `reports/slices_val.csv` / `.json` (paired difference where the slice spans ≥ 2
deployments). **Holdout val has no red-lit frames, so there is no red-lit slice here; red-lit effects need the 5-fold
CV.**""")
code(r"""
for b in [a for a in evals if a != "baseline"]:
    if "baseline" not in evals:
        break
    cmp = E.compare({"holdout": [evals["baseline"]]}, {"holdout": [evals[b]]}, n=2000)
    cmp.update(a="baseline", b=b, split="val", seeds=1, note="single seed screening; confirm with folds/seeds")
    (WORK / "reports" / f"comparison_{b}_vs_baseline_val.json").write_text(json.dumps(cmp, indent=2))
    print(f"\n{b} vs baseline")
    for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi"):
        c = cmp[m]
        print(f"  {m:15s} baseline {c['a']:.3f} | {b} {c['b']:.3f} | diff {c['diff']:+.3f} "
              f"(95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}) | P({b} better) {c['prob_b_better']:.2f}")
    print(f"  deployments where {b} is better: {cmp['groups_b_better']} / {len(cmp['per_group_ap50_95_diff'])}")

import csv
preds = {a: E.load_predictions(WORK / "predictions" / f"{a}_val.jsonl") for a in evals}
slice_rows = []
for tag in ("all",) + E.TAGS:
    rows = val_rows if tag == "all" else [r for r in val_rows if tag in tags(r["id"])]
    if not rows:
        print(f"slice {tag}: no val frames" + (" -> needs the 5-fold CV (docs/EVALUATION.md)" if tag == "red_lit" else ""))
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
print(f"\n{'slice':13s} {'arm':9s} {'imgs':>5s} {'grp':>3s} {'AP50-95':>7s} {'AP50':>6s} {'diff':>7s}  95% CI")
for r in slice_rows:
    ci = f"{r['ci_low']:+.3f} to {r['ci_high']:+.3f}" if r.get("ci_low") is not None else ""
    print(f"{r['slice']:13s} {r['arm']:9s} {r['images']:5d} {r['groups']:3d} {fmt(r['ap50_95'], '.3f'):>7s} "
          f"{fmt(r['ap50'], '.3f'):>6s} {fmt(r.get('ap50_95_diff'), '+.3f'):>7s}  {ci}")
""")

md("## 9. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
import platform, zipfile
(WORK / "run_info.json").write_text(json.dumps(dict(
    experiment="augmentation_v1", smoke_test=SMOKE_TEST, model=MODEL, imgsz=IMGSZ, epochs=EPOCHS, patience=PATIENCE,
    batch=BATCH, seed=SEED, baseline_weights=BASELINE_WEIGHTS, run_arms=RUN_ARMS, arms=arm_info,
    paste_settings=dict(share=PASTE_SHARE, per_image=PASTE_PER_IMG, margin=PASTE_MARGIN, scale=PASTE_SCALE,
                        flip=PASTE_FLIP, blend=PASTE_BLEND, min_pool=PASTE_MIN_POOL, max_dlab=PASTE_MAX_DLAB,
                        texture=PASTE_TEXTURE, exclude_crops=PASTE_EXCLUDE_CROPS, min_detail=PASTE_MIN_DETAIL),
    ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"]), indent=2, default=str))
if (SCRATCH / "lobster_water_aug.py").exists():
    shutil.copy2(SCRATCH / "lobster_water_aug.py", WORK / "lobster_water_aug.py")
with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "run_info.json", WORK / "lobster_water_aug.py", *WORK.glob("reports/*"), *WORK.glob("predictions/*"),
              *WORK.glob("runs/*/weights/best.pt"), *WORK.glob("runs/*/results.csv"), *WORK.glob("runs/*/args.yaml"),
              *WORK.glob("runs/*/results.png")]:
        if p.is_file():
            z.write(p, p.relative_to(WORK))
shutil.rmtree(SCRATCH, ignore_errors=True)   # synthetic images, views, run folders, sheets
leftover = [str(q.relative_to(WORK)) for q in WORK.rglob("*") if q.suffix.lower() in (".png", ".jpg", ".jpeg")
            and q.name != "results.png"]
assert not leftover, f"image files left in the output: {leftover[:5]}"
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
out = Path(__file__).with_name("Lobster_Augmentation_Training.ipynb")
nbf.write(nb, out)
print("cells", len(cells), "->", out)
