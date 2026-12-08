"""Builds Lobster_PseudoLabel_Training.ipynb (readable cells, no hidden code)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: baseline + pseudo-labelling (canonical-v2)

This notebook runs the whole experiment in one go:

| Stage | What happens | Output |
|---|---|---|
| 1. Baseline | Train YOLO11n on the human labels (canonical-v2 train split) | `baseline` model + validation report |
| 2. Pseudo-label | Baseline labels images that have no labels: zExtra, the excluded *train* frames, and missed lobsters in labelled train frames | pseudo labels + a review list |
| 3. Student | Train a fresh YOLO11n on human + confident pseudo labels | `student` model + validation report |
| 4. Compare | Paired comparison of student vs baseline on the **same human-labelled validation set** | `comparison.json` |

**Rules that keep the result honest**
* Validation and test frames are never pseudo-labelled or changed. Only training data grows.
* Test is not evaluated here. Pick the final model on validation first.
* Pseudo labels are model output, not ground truth. Images with uncertain detections are left out and listed for human review.

**How to run:** attach the two input datasets (see the instructions), turn on **GPU T4 x1**, then use
**Save Version → Save & Run All (Commit)** so it keeps running if you close the browser. Do a quick
`SMOKE_TEST = True` run first if you like (about 5 minutes).
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
from pathlib import Path

SMOKE_TEST   = False          # True = tiny fast run to check the pipeline works (results meaningless)

MODEL        = "yolo11n.pt"   # pretrained COCO weights, downloaded automatically
IMGSZ        = 960            # training/inference size (median lobster ~165 px at full res -> ~80 px)
EPOCHS       = 60
PATIENCE     = 20             # stop early if val mAP has not improved for this many epochs
BATCH        = 8              # fits a T4 (16 GB) at 960 px for yolo11n
SEED         = 42

# Pseudo-label thresholds (initial choices, not tuned)
HIGH_CONF    = 0.50           # boxes at/above this become pseudo labels
LOW_CONF     = 0.20           # boxes between LOW and HIGH are "uncertain" -> image goes to review, not training
NEW_BOX_IOU  = 0.30           # in labelled frames, a confident box overlapping a human box less than this = "missed lobster"
USE_EMPTY_UNLABELLED = False  # if True, unlabelled images with no detections are added as negatives (risky)

RUN_BASELINE = True
RUN_PSEUDO   = True
RUN_STUDENT  = True
BASELINE_WEIGHTS = None       # set to a path of an earlier best.pt to skip stage 1 training

INPUT = Path("/kaggle/input")
WORK  = Path("/kaggle/working")
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.177"], check=True)
import ultralytics, torch
print("ultralytics", ultralytics.__version__, "| torch", torch.__version__,
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)")
DEVICE = 0 if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu" and not SMOKE_TEST:
    raise SystemExit("No GPU. In the right panel set Accelerator -> GPU T4 x1, or set SMOKE_TEST = True.")
""")

md("""## 3. Find the kit and the images
The kit (`lobster_kit`) holds the canonical-v2 labels, split and evaluator. Images are found by file name
anywhere under `/kaggle/input`, so the folder layout of your image dataset does not matter.""")
code(r"""
import json, hashlib, random, shutil, time
import numpy as np

kit_hits = sorted(INPUT.rglob("canonical_v2/images.json"))
assert kit_hits, "lobster_kit not found. Attach the lobster-kit dataset (Add Input)."
CANON = kit_hits[0].parent
sys.path.insert(0, str(CANON.parent))
from underwater_lobster import canonical as C, evaluation as E

summary = json.loads((CANON / "summary.json").read_text())
assert summary["version"] == "canonical-v2", summary["version"]
records   = C.load(CANON)
excluded  = json.loads((CANON / "excluded.json").read_text())
conditions = json.loads((CANON / "conditions.json").read_text())["images"]
LABELS = CANON / "labels"

IMG_EXT = {".png", ".jpg", ".jpeg"}
by_stem, all_paths = {}, {}
for p in sorted(INPUT.rglob("*")):
    if p.suffix.lower() in IMG_EXT and "lobster_kit" not in p.parts:
        all_paths.setdefault(p.stem, []).append(p)
        by_stem.setdefault(p.stem, p)
print(f"kit: {CANON} | {len(records)} labelled-set images, {len(excluded)} excluded")
print(f"images found under {INPUT}: {len(by_stem)}")

# Guard 1: the same file name in two attached datasets must be the same file. Otherwise an enhanced
# copy could be trained on while the evaluator reads the raw one (or the other way round).
conflicts = [ps for ps in all_paths.values()
             if len(ps) > 1 and len({hashlib.md5(q.read_bytes()).hexdigest() for q in ps}) > 1]
if conflicts:
    raise SystemExit(f"{len(conflicts)} file names exist with DIFFERENT content, e.g. {[str(q) for q in conflicts[0]]}. "
                     "Attach only the raw images (remove enhanced/augmented datasets).")
print(f"duplicate names with identical content (harmless): {sum(len(ps) > 1 for ps in all_paths.values())}")

# Guard 2: raw GoPro frames are strongly coloured (median channel-mean spread ~150 on this dataset);
# the enhanced exports (fusion_mild, grayscale) are near-grey (spread ~1-2).
def colour_spread(paths):
    import cv2
    s = [np.ptp(cv2.imread(str(q), cv2.IMREAD_REDUCED_COLOR_4).reshape(-1, 3).mean(0)) for q in paths]
    return float(np.median(s)) if s else None
def check_raw(stems, what):
    sample = sorted(stems)[::max(1, len(stems) // 150)]
    if not sample:
        return
    med = colour_spread([by_stem[s] for s in sample])
    print(f"{what}: median colour spread {med:.0f} over {len(sample)} images (raw ~150, enhanced < 10)")
    if med < 40:
        raise SystemExit(f"{what} look enhanced, not raw. Attach the original images.")
check_raw([r["id"] for r in records if r["id"] in by_stem], "labelled images")

missing = [r["id"] for r in records if r["id"] not in by_stem]
if missing and not SMOKE_TEST:
    raise SystemExit(f"{len(missing)} canonical images not found, e.g. {missing[:3]}. Attach the original image dataset.")
if missing:
    print(f"SMOKE_TEST: ignoring {len(missing)} canonical images that are not attached")
    records = [r for r in records if r["id"] in by_stem]

parts = C.partition(records, "holdout")
train_rows, val_rows = parts["train"], parts["val"]
VAL_TEST_GROUPS = {r["group"] for r in parts["val"] + parts["test"]}
VAL_TEST_GROUPS |= {r["group"] for r in excluded if r["split"] in ("val", "test")}

if SMOKE_TEST:
    random.Random(0).shuffle(train_rows); random.Random(0).shuffle(val_rows)
    train_rows, val_rows = train_rows[:48], val_rows[:24]
    EPOCHS, PATIENCE, IMGSZ, BATCH = 2, 2, 320, 4
print(f"train {len(train_rows)} | val {len(val_rows)} | test (not used here) {len(parts['test'])}")
""")

md("""### Unlabelled pool for pseudo-labelling
* **zExtra**: images whose deployment is not in any validation/test deployment.
* **Excluded train frames**: the audit found lobsters (or was unsure) but they have no boxes yet.

Excluded val/test frames are never used.""")
code(r"""
canon_ids = {r["id"] for r in C.load(CANON)}
excluded_ids = {r["id"] for r in excluded}
pool = []
for r in excluded:
    if r["split"] == "train" and r["id"] in by_stem:
        pool.append(dict(id=r["id"], source="excluded_train", group=r["group"], image=r["image"]))
seen_hash = set()
skipped_group = 0
for stem, p in sorted(by_stem.items()):
    if stem in canon_ids or stem in excluded_ids or "__" in stem:
        continue  # labelled set, excluded set, or augmented copies
    try:
        g = C.group_key(stem)
    except ValueError:
        continue
    if g in VAL_TEST_GROUPS:
        skipped_group += 1; continue
    h = hashlib.md5(p.read_bytes()).hexdigest()
    if h in seen_hash:
        continue
    seen_hash.add(h)
    pool.append(dict(id=stem, source="unlabelled", group=g, image=f"zExtra Photos/{p.name}"))
if SMOKE_TEST:
    pool = [x for x in pool if x["source"] == "unlabelled"][:12] + [x for x in pool if x["source"] == "excluded_train"][:12]
print(f"pseudo-label pool: {len(pool)} images "
      f"({sum(x['source']=='unlabelled' for x in pool)} unlabelled, {sum(x['source']=='excluded_train' for x in pool)} excluded-train); "
      f"skipped {skipped_group} in val/test deployments")
assert not {x["group"] for x in pool} & VAL_TEST_GROUPS, "leakage guard"
unl = [x["id"] for x in pool if x["source"] == "unlabelled"]
if unl:
    check_raw(unl, "unlabelled (zExtra) images")
elif not SMOKE_TEST:
    print("WARNING: no unlabelled images found. Attach the raw zExtra Photos dataset, or only excluded-train frames are pseudo-labelled.")
""")

md("## 4. Helpers")
code(r"""
def label_text(rec_id):
    return (LABELS / f"{rec_id}.txt").read_text()

def boxes_to_text(boxes):
    return "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes)

def make_view(name, train_items, val_items):
    # train_items/val_items: list of (image_path, yolo_label_text). Symlinks images; writes labels.
    root = WORK / "views" / name
    if root.exists():
        shutil.rmtree(root)
    for split, items in (("train", train_items), ("val", val_items)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for img, text in items:
            (root / "images" / split / img.name).symlink_to(img)
            (root / "labels" / split / f"{img.stem}.txt").write_text(text)
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [lobster]\n")
    return yaml

def train(name, yaml):
    from ultralytics import YOLO
    t0 = time.time()
    res = YOLO(MODEL).train(data=str(yaml), epochs=EPOCHS, patience=PATIENCE, imgsz=IMGSZ, batch=BATCH,
                            seed=SEED, deterministic=True, device=DEVICE, workers=4, cache="ram",
                            project=str(WORK / "runs"), name=name, exist_ok=True, plots=True, verbose=False)
    best = Path(res.save_dir) / "weights" / "best.pt"
    print(f"{name}: trained in {(time.time()-t0)/60:.1f} min -> {best}")
    return best

def predict(weights, rows, tag):
    out = WORK / "predictions" / f"{tag}.jsonl"
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        out.unlink(); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(weights, rows, INPUT, out, imgsz=IMGSZ, device=DEVICE)
    return E.load_predictions(out)

def evaluate(weights, tag):
    preds = predict(weights, val_rows, f"{tag}_val")
    ev = E.Evaluation(val_rows, preds, conditions)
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

train_items = [(by_stem[r["id"]], label_text(r["id"])) for r in train_rows]
val_items   = [(by_stem[r["id"]], label_text(r["id"])) for r in val_rows]
""")

md("""## 5. Stage 1: baseline on human labels
Ultralytics' default augmentation is on (flips, HSV colour jitter, scale/translate, mosaic). The training
log prints minutes per epoch. Note the number, because it tells you how long later runs will take.""")
code(r"""
if RUN_BASELINE:
    if BASELINE_WEIGHTS:
        base_w = Path(BASELINE_WEIGHTS)
    else:
        base_w = train("baseline", make_view("baseline", train_items, val_items))
    ev_base, rep_base = evaluate(base_w, "baseline")
""")

md("""## 6. Stage 2: pseudo-labelling
For every image in the pool, and every labelled **train** frame:
* boxes with confidence ≥ `HIGH_CONF` become pseudo labels (in labelled frames only if they don't overlap a human box, i.e. a likely missed lobster);
* if an image has any box between `LOW_CONF` and `HIGH_CONF`, the image is **not** used for training and goes to the review list instead;
* unlabelled images with no confident box are skipped (unless `USE_EMPTY_UNLABELLED`).""")
code(r"""
def to_yolo(b, W, H):
    x1, y1, x2, y2 = np.clip(b[:4], 0, [W, H, W, H])
    return [((x1 + x2) / 2) / W, ((y1 + y2) / 2) / H, (x2 - x1) / W, (y2 - y1) / H]

if RUN_PSEUDO:
    import cv2
    pool_preds  = predict(base_w, pool, "pool")
    train_preds = predict(base_w, train_rows, "train_labelled")
    pseudo, review, stats = {}, [], dict(pool_used=0, pool_review=0, pool_empty=0, new_boxes_in_labelled=0, labelled_review=0)
    for x in pool:
        d = pool_preds.get(x["id"], np.zeros((0, 5)))
        H, W = cv2.imread(str(by_stem[x["id"]])).shape[:2]
        hi, mid = d[d[:, 4] >= HIGH_CONF], d[(d[:, 4] >= LOW_CONF) & (d[:, 4] < HIGH_CONF)]
        if len(mid):
            stats["pool_review"] += 1
            review.append(dict(x, reason="uncertain", n_confident=len(hi), n_uncertain=len(mid),
                               max_uncertain=float(mid[:, 4].max()), W=W, H=H, boxes=d[d[:, 4] >= LOW_CONF].tolist()))
        elif len(hi) or USE_EMPTY_UNLABELLED:
            pseudo[x["id"]] = dict(x, boxes=[to_yolo(b, W, H) for b in hi], W=W, H=H)
            stats["pool_used"] += 1
        else:
            stats["pool_empty"] += 1
    added = {}
    for r in train_rows:
        d = train_preds.get(r["id"], np.zeros((0, 5)))
        gt = E.gt_xyxy(r)
        if len(d) and len(gt):
            d = d[E.iou_matrix(d[:, :4], gt).max(axis=1) < NEW_BOX_IOU]
        hi, mid = d[d[:, 4] >= HIGH_CONF], d[(d[:, 4] >= LOW_CONF) & (d[:, 4] < HIGH_CONF)]
        if len(hi):
            added[r["id"]] = [to_yolo(b, r["width"], r["height"]) for b in hi]
            stats["new_boxes_in_labelled"] += len(hi)
        if len(mid):
            stats["labelled_review"] += 1
            review.append(dict(id=r["id"], source="labelled_train", group=r["group"], image=r["image"], reason="possible missed lobster",
                               n_confident=len(hi), n_uncertain=len(mid), max_uncertain=float(mid[:, 4].max()),
                               W=r["width"], H=r["height"], boxes=d[d[:, 4] >= LOW_CONF].tolist(),
                               human_boxes=gt.tolist()))
    print(json.dumps(stats, indent=1))

    PL = WORK / "pseudo_labels"
    if PL.exists(): shutil.rmtree(PL)
    (PL / "labels").mkdir(parents=True)
    for k, v in pseudo.items():
        (PL / "labels" / f"{k}.txt").write_text(boxes_to_text(v["boxes"]))
    for k, v in added.items():
        (PL / "labels" / f"{k}__added.txt").write_text(boxes_to_text(v))
    (PL / "pseudo_manifest.json").write_text(json.dumps(dict(
        teacher=str(base_w), high_conf=HIGH_CONF, low_conf=LOW_CONF, new_box_iou=NEW_BOX_IOU,
        use_empty_unlabelled=USE_EMPTY_UNLABELLED, stats=stats,
        pool_images={k: {kk: v[kk] for kk in ("source", "group", "image", "boxes")} for k, v in pseudo.items()},
        added_to_labelled=added), indent=1))
""")

md("""### Review list
`review/review.csv` lists the uncertain images, most uncertain first. `review/sheets/` has up to 150 of them
with boxes drawn: **orange** = model box (with score), **cyan** = existing human box. `review/label_studio_tasks.json`
loads the same images into Label Studio with the boxes pre-filled (same setup as `label_studio_v1`).""")
code(r"""
if RUN_PSEUDO:
    import csv, urllib.parse
    RV = WORK / "review"
    if RV.exists(): shutil.rmtree(RV)
    (RV / "sheets").mkdir(parents=True)
    review.sort(key=lambda z: (-z["n_uncertain"], -z["max_uncertain"]))
    with open(RV / "review.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "source", "reason", "n_confident", "n_uncertain", "max_uncertain_score", "image"])
        for z in review:
            w.writerow([z["id"], z["source"], z["reason"], z["n_confident"], z["n_uncertain"], round(z["max_uncertain"], 3), z["image"]])
    for z in review[:150]:
        im = cv2.imread(str(by_stem[z["id"]]))
        for b in z.get("human_boxes", []):
            cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:4])), (255, 255, 0), 3)
        for b in z["boxes"]:
            cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:4])), (0, 140, 255), 3)
            cv2.putText(im, f"{b[4]:.2f}", (int(b[0]), max(20, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 2)
        cv2.imwrite(str(RV / "sheets" / f"{z['id']}.jpg"), cv2.resize(im, (1280, int(im.shape[0] * 1280 / im.shape[1]))),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    def rect(b, W, H, score=None):
        x1, y1, x2, y2 = b[:4]
        out = dict(type="rectanglelabels", from_name="label", to_name="image", original_width=W, original_height=H,
                   value=dict(x=100*x1/W, y=100*y1/H, width=100*(x2-x1)/W, height=100*(y2-y1)/H, rotation=0, rectanglelabels=["lobster"]))
        if score is not None: out["score"] = round(float(score), 3)
        return out
    tasks = [dict(data=dict(image="/data/local-files/?d=" + urllib.parse.quote(z["image"]), id=z["id"], split="train",
                            audit_verdict=z["reason"], audit_note=f"{z['n_uncertain']} uncertain box(es), max {z['max_uncertain']:.2f}"),
                  predictions=[dict(model_version="baseline-teacher",
                                    result=[rect(b, z["W"], z["H"]) for b in z.get("human_boxes", [])] +
                                           [rect(b, z["W"], z["H"], b[4]) for b in z["boxes"]])])
             for z in review]
    (RV / "label_studio_tasks.json").write_text(json.dumps(tasks, indent=1))
    print(f"review list: {len(review)} images ({sum(z['source']=='labelled_train' for z in review)} labelled-train, "
          f"{sum(z['source']!='labelled_train' for z in review)} unlabelled/excluded); sheets for {min(150, len(review))}")
""")

md("""## 7. Stage 3: student on human + pseudo labels
Same recipe, same seed, same validation set. Only the training data differs.""")
code(r"""
if RUN_STUDENT:
    assert RUN_PSEUDO, "Stage 3 needs Stage 2 in the same run"
    student_train = []
    for r in train_rows:
        text = label_text(r["id"]) + boxes_to_text(added.get(r["id"], []))
        student_train.append((by_stem[r["id"]], text))
    for k, v in pseudo.items():
        student_train.append((by_stem[k], boxes_to_text(v["boxes"])))
    print(f"student train images: {len(student_train)} (baseline had {len(train_items)}); "
          f"boxes added to labelled frames: {sum(len(v) for v in added.values())}")
    stud_w = train("student", make_view("student", student_train, val_items))
    ev_stud, rep_stud = evaluate(stud_w, "student")
""")

md("""## 8. Compare student vs baseline (validation only)
A paired group bootstrap: deployments are resampled and the *same* resample is applied to both models.
**Read it as:** if the 95% interval for the difference (student − baseline) is entirely above 0, the student
is better on this validation set. This is one seed per model, so treat it as a first result; confirm with
more seeds or folds before deciding.""")
code(r"""
if RUN_STUDENT:
    cmp = E.compare({"holdout": [ev_base]}, {"holdout": [ev_stud]}, n=2000)
    cmp.update(a="baseline", b="student", split="val", seeds=1, note="single seed; confirm with more seeds/folds")
    (WORK / "reports" / "comparison_val.json").write_text(json.dumps(cmp, indent=2))
    for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi"):
        c = cmp[m]
        print(f"{m:15s} baseline {c['a']:.3f} | student {c['b']:.3f} | diff {c['diff']:+.3f} "
              f"(95% CI {c['ci_low']:+.3f} to {c['ci_high']:+.3f}) | P(student better) {c['prob_b_better']:.2f}")
    print(f"deployments where student is better: {cmp['groups_b_better']} / {len(cmp['per_group_ap50_95_diff'])}")
""")

md("## 9. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
import platform
(WORK / "run_info.json").write_text(json.dumps(dict(
    smoke_test=SMOKE_TEST, model=MODEL, imgsz=IMGSZ, epochs=EPOCHS, patience=PATIENCE, batch=BATCH, seed=SEED,
    high_conf=HIGH_CONF, low_conf=LOW_CONF, new_box_iou=NEW_BOX_IOU, use_empty_unlabelled=USE_EMPTY_UNLABELLED,
    ultralytics=ultralytics.__version__, torch=torch.__version__, python=platform.python_version(),
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    canonical=summary["version"], canonical_fingerprint=summary["content_fingerprint"]), indent=2))
import zipfile
with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [WORK / "run_info.json", *WORK.glob("reports/*"), *WORK.glob("predictions/*"),
              *WORK.glob("pseudo_labels/**/*"), *WORK.glob("review/**/*"),
              *WORK.glob("runs/*/weights/best.pt"), *WORK.glob("runs/*/results.csv"), *WORK.glob("runs/*/args.yaml"),
              *WORK.glob("runs/*/results.png")]:
        if p.is_file():
            z.write(p, p.relative_to(WORK))
shutil.rmtree(WORK / "views", ignore_errors=True)   # symlink views are not needed in the saved output
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
nbf.write(nb, "Lobster_PseudoLabel_Training.ipynb")
print("cells", len(cells))
