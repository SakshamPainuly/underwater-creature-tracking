"""Builds Lobster_External_Data_Training.ipynb (readable cells, no hidden code).

Experiment: does adding the Zenodo KSO lobster set to the *training* split improve detection on our own
human-labelled validation split? Same recipe as the baseline in Lobster_PseudoLabel_Training.ipynb.
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: does the Zenodo lobster set help? (canonical-v2)

| Arm | Training data | Validation |
|---|---|---|
| `baseline` | our canonical-v2 train split only | our val split (human labels) |
| `plus_kso` | + Zenodo KSO European-lobster frames (baited cameras above pots, Sweden; 932 images, 380 boxes, 562 empty) | same |

Both arms use the same model, recipe, seed and validation set. Only the training images differ.
External data is **never** used for validation or test. `plus_kso` is compared with the baseline using the
paired group bootstrap from `underwater_lobster/evaluation.py`.

**Inputs to attach (Add Input):**
1. `lobster-kit` (canonical-v2 labels + evaluator), as for the pseudo-label notebook.
2. The original images (Set 100 + Set 2000), as for the pseudo-label notebook.
3. `lobster-external-v1`: upload `artifacts/external_v1.zip` as a private dataset with this name.

Then **GPU T4 x1**, Internet on,
**Save Version → Save & Run All**. Download `lobster_results.zip`.

**Time:** about 2–4 h per model on a T4 (estimate). To save one model's time, set
`BASELINE_WEIGHTS` to the baseline `best.pt` from the pseudo-label run (same recipe, same data).
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
import os
from pathlib import Path

SMOKE_TEST   = os.environ.get("LOBSTER_SMOKE") == "1"   # True = tiny fast run (results meaningless)

MODEL        = "yolo11n.pt"   # identical recipe to the pseudo-label baseline
IMGSZ        = 960
EPOCHS       = 60
PATIENCE     = 20
BATCH        = 8
SEED         = 42

RUN_ARMS = ["baseline", "plus_kso"]
BASELINE_WEIGHTS = None       # path to an earlier baseline best.pt (same recipe) to skip training it again

# External sources. slug = the Kaggle dataset folder name under /kaggle/input.
# keep_negatives: also use frames whose labels are empty (annotated as "no lobster").
SOURCES = {"kso": dict(slug="lobster-external-v1", keep_negatives=True, max_images=None)}
ARMS = {"baseline": [], "plus_kso": ["kso"]}
LOBSTER_CLASS = r"lobster|homarus|gammarus"   # class names mapped to "lobster"; others dropped

INPUT = Path(os.environ.get("LOBSTER_INPUT", "/kaggle/input"))
WORK  = Path(os.environ.get("LOBSTER_WORK", "/kaggle/working"))
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
if not os.environ.get("LOBSTER_INPUT"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.177"], check=True)
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu" and not SMOKE_TEST:
    raise SystemExit("No GPU. In the right panel set Accelerator -> GPU T4 x1, or set SMOKE_TEST = True.")
""")

md("""## 3. Find the external sources
Each source is a YOLO export (`images/` + `labels/` folders, a `data.yaml` with class names). Polygon labels
are turned into boxes. Only classes matching `LOBSTER_CLASS` are kept. An image is used if it has a lobster
box, or (for `keep_negatives` sources) if it has no boxes at all. Images whose only boxes are other classes are
dropped. Exact duplicate files are dropped.""")
code(r"""
import json, hashlib, random, re, shutil, time
import numpy as np, yaml, cv2

IMG_EXT = {".png", ".jpg", ".jpeg"}

def find_slug(slug, max_depth=4):
    for dirpath, dirnames, _ in os.walk(INPUT):
        depth = len(Path(dirpath).relative_to(INPUT).parts)
        if Path(dirpath).name == slug:
            return Path(dirpath)
        if depth >= max_depth:
            dirnames[:] = []
    return None

def class_names(yaml_path):
    names = yaml.safe_load(yaml_path.read_text()).get("names", [])
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}

def to_box(vals):
    if len(vals) == 4:
        return vals
    xs, ys = vals[0::2], vals[1::2]
    x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

def load_source(key, cfg):
    root = find_slug(cfg["slug"])
    if root is None:
        print(f"WARNING {key}: dataset '{cfg['slug']}' not attached, skipped"); return []
    yamls = sorted(root.rglob("data.yaml"))
    if not yamls:
        print(f"WARNING {key}: no data.yaml under {root}, skipped"); return []
    names = class_names(yamls[0])
    keep = {i for i, n in names.items() if re.search(LOBSTER_CLASS, str(n), re.I)}
    print(f"{key}: {root} | classes {names} | kept as lobster: {sorted(keep)}")
    if not keep:
        print(f"WARNING {key}: no lobster class, skipped"); return []
    items, seen, stats = [], set(), dict(images=0, no_label_file=0, other_class_only=0, negatives_dropped=0, duplicates=0)
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and "images" in p.parts):
        stats["images"] += 1
        parts = list(img.parts); i = len(parts) - 1 - parts[::-1].index("images"); parts[i] = "labels"
        lab = Path(*parts).with_suffix(".txt")
        if not lab.exists():
            stats["no_label_file"] += 1; continue
        rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
        boxes = [to_box(list(map(float, r[1:]))) for r in rows if int(float(r[0])) in keep]
        if not boxes and rows:
            stats["other_class_only"] += 1; continue
        if not boxes and not cfg["keep_negatives"]:
            stats["negatives_dropped"] += 1; continue
        h = hashlib.md5(img.read_bytes()).hexdigest()
        if h in seen:
            stats["duplicates"] += 1; continue
        seen.add(h)
        items.append(dict(source=key, path=img, boxes=boxes))
    if cfg["max_images"] and len(items) > cfg["max_images"]:
        random.Random(SEED).shuffle(items); items = sorted(items[:cfg["max_images"]], key=lambda x: str(x["path"]))
        stats["capped_to"] = cfg["max_images"]
    rel = [np.sqrt(b[2] * b[3]) for x in items for b in x["boxes"]]
    stats.update(used=len(items), used_negatives=sum(not x["boxes"] for x in items), boxes=len(rel),
                 median_rel_box_size=round(float(np.median(rel)), 3) if rel else None, root=str(root))
    print(f"  {key}: {json.dumps(stats)}")
    return items

external = {k: load_source(k, v) for k, v in SOURCES.items()}
if not external["kso"]:
    raise SystemExit("Zenodo KSO data not found. Upload artifacts/external_v1.zip as dataset 'lobster-external-v1' and attach it.")
""")

md("""## 4. Find the kit and our images
Same checks as the pseudo-label notebook: images are found by file name; the same name with different content,
or images that look enhanced rather than raw, stop the run. External dataset folders are excluded from this search.""")
code(r"""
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
ext_dirs = {find_slug(v["slug"]) for v in SOURCES.values()} - {None}

by_stem, all_paths = {}, {}
for dirpath, dirnames, files in os.walk(INPUT, followlinks=True):
    if Path(dirpath) in ext_dirs or "lobster_kit" in Path(dirpath).parts:
        dirnames[:] = []; continue
    for f in sorted(files):
        p = Path(dirpath) / f
        if p.suffix.lower() in IMG_EXT:
            all_paths.setdefault(p.stem, []).append(p)
            by_stem.setdefault(p.stem, p)
conflicts = [ps for ps in all_paths.values()
             if len(ps) > 1 and len({hashlib.md5(q.read_bytes()).hexdigest() for q in ps}) > 1]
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
for k, v in external.items():
    if v:
        print(f"{k}: median colour spread {colour_spread([x['path'] for x in v[::max(1, len(v) // 100)]]):.0f}")

missing = [r["id"] for r in records if r["id"] not in by_stem]
if missing and not SMOKE_TEST:
    raise SystemExit(f"{len(missing)} canonical images not found, e.g. {missing[:3]}. Attach the original image dataset.")
records = [r for r in records if r["id"] in by_stem]
parts = C.partition(records, "holdout")
train_rows, val_rows = parts["train"], parts["val"]
if SMOKE_TEST:
    random.Random(0).shuffle(train_rows); random.Random(0).shuffle(val_rows)
    train_rows, val_rows = train_rows[:48], val_rows[:24]
    external = {k: v[::max(1, len(v) // 24)][:24] for k, v in external.items()}
    EPOCHS, PATIENCE, IMGSZ, BATCH = 2, 2, 320, 4
ours_rel = [np.sqrt(b[2] * b[3]) for r in train_rows for b in
            [list(map(float, l.split()[1:])) for l in (LABELS / f"{r['id']}.txt").read_text().splitlines() if l.strip()]]
print(f"train {len(train_rows)} | val {len(val_rows)} | test (not used) {len(parts['test'])} | "
      f"our median rel box size {np.median(ours_rel):.3f}")
""")

md("## 5. Helpers")
code(r"""
def boxes_to_text(boxes):
    return "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes)

def make_view(name, train_items, val_items):
    # items: (image_path, yolo_label_text, link_name). Symlinks images; writes labels.
    root = WORK / "views" / name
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

def train(name, yaml_path):
    from ultralytics import YOLO
    t0 = time.time()
    res = YOLO(MODEL).train(data=str(yaml_path), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                            seed=SEED, deterministic=True, device=DEVICE, workers=4, cache="ram",
                            project=str(WORK / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    print(f"{name}: trained in {(time.time()-t0)/60:.1f} min -> {best}")
    return best

def evaluate(weights, tag):
    out = WORK / "predictions" / f"{tag}_val.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink(); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(weights, val_rows, INPUT, out, imgsz=IMGSZ, device=DEVICE)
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

ours_train = [(by_stem[r["id"]], (LABELS / f"{r['id']}.txt").read_text(), r["id"]) for r in train_rows]
val_items  = [(by_stem[r["id"]], (LABELS / f"{r['id']}.txt").read_text(), r["id"]) for r in val_rows]
""")

md("""## 6. Train and evaluate each arm
The training log prints minutes per epoch.""")
code(r"""
evals, arm_info = {}, {}
for arm in RUN_ARMS:
    srcs = [s for s in ARMS[arm] if external.get(s)]
    if arm != "baseline" and not srcs:
        print(f"{arm}: no external data attached, skipped"); continue
    dup = [a for a, v in arm_info.items() if v["sources"] == srcs]
    if dup:
        print(f"{arm}: same training data as {dup[0]} (a source is missing), skipped"); continue
    ext_items = [(x["path"], boxes_to_text(x["boxes"]), f"ext_{x['source']}__{i:05d}")
                 for s in srcs for i, x in enumerate(external[s])]
    arm_info[arm] = dict(sources=srcs, our_train_images=len(ours_train), external_images=len(ext_items),
                         external_boxes=sum(len(x["boxes"]) for s in srcs for x in external[s]))
    print(f"\n=== {arm}: {json.dumps(arm_info[arm])}")
    if arm == "baseline" and BASELINE_WEIGHTS:
        w = Path(BASELINE_WEIGHTS)
    else:
        w = train(arm, make_view(arm, ours_train + ext_items, val_items))
    evals[arm] = evaluate(w, arm)[0]
""")

md("""## 7. Compare plus_kso with the baseline (validation only)
Paired group bootstrap: deployments are resampled and the *same* resample is applied to both models.
If the 95% interval for the difference (arm − baseline) is entirely above 0, the arm is better on this
validation set. One seed per model: treat it as a screening result. Before adopting external data,
confirm under the pre-registered rule in `docs/EVALUATION.md` (5 folds, at least 2 seeds).""")
code(r"""
pairs = [(a, "baseline") for a in evals if a != "baseline"]
for b, a in pairs:
    if a not in evals:
        continue
    cmp = E.compare({"holdout": [evals[a]]}, {"holdout": [evals[b]]}, n=2000)
    cmp.update(a=a, b=b, split="val", seeds=1, note="single seed screening; confirm with folds/seeds")
    (WORK / "reports" / f"comparison_{b}_vs_{a}_val.json").write_text(json.dumps(cmp, indent=2))
    print(f"\n{b} vs {a}")
    for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi"):
        c = cmp[m]
        print(f"  {m:15s} {a} {c['a']:.3f} | {b} {c['b']:.3f} | diff {c['diff']:+.3f} "
              f"(95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}) | P({b} better) {c['prob_b_better']:.2f}")
    print(f"  deployments where {b} is better: {cmp['groups_b_better']} / {len(cmp['per_group_ap50_95_diff'])}")
""")

md("## 8. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
import platform, zipfile
(WORK / "run_info.json").write_text(json.dumps(dict(
    experiment="external_data_v1", smoke_test=SMOKE_TEST, model=MODEL, imgsz=IMGSZ, epochs=EPOCHS, patience=PATIENCE,
    batch=BATCH, seed=SEED, baseline_weights=BASELINE_WEIGHTS, arms=arm_info,
    sources={k: dict(SOURCES[k], used=len(v)) for k, v in external.items()},
    ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"]), indent=2, default=str))
with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "run_info.json", *WORK.glob("reports/*"), *WORK.glob("predictions/*"),
              *WORK.glob("runs/*/weights/best.pt"), *WORK.glob("runs/*/results.csv"), *WORK.glob("runs/*/args.yaml"),
              *WORK.glob("runs/*/results.png")]:
        if p.is_file():
            z.write(p, p.relative_to(WORK))
shutil.rmtree(WORK / "views", ignore_errors=True)
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbf.write(nb, "Lobster_External_Data_Training.ipynb")
print("cells", len(cells))
