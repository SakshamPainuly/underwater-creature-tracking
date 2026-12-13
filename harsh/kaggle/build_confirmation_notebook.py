"""Builds Lobster_Fold_Confirmation.ipynb (readable cells, no hidden code).

Confirmation of the 29 Oct screening winners (YOLO11s 0.477, imgsz 1280 0.473 vs YOLO11n 0.463 on holdout val, one
seed) under the pre-registered rule in docs/EVALUATION.md: 5 grouped CV folds, at least 2 seeds per fold.
Resumable across Kaggle sessions: each (arm, fold, seed) writes its own predictions; a later session attached as an
input skips the runs it already finished, and the analysis always uses every finished run.
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Lobster detector: 5-fold confirmation of YOLO11s (canonical-v2)

The 29 Oct screen (`Lobster_Preprocessing_Screen.ipynb`, holdout val, one seed) found two arms above the YOLO11n
baseline (0.463): **YOLO11s** 0.477 and **imgsz 1280** 0.473, both with 95% intervals touching 0. Under
`docs/EVALUATION.md` an arm is adopted only if, on the **5-fold CV with at least 2 seeds per fold**:

1. the 95% interval for ΔAP50-95 (B − A) lies above 0, **and**
2. recall@0.5fppi does not fall on any condition slice by more than the baseline's seed-to-seed SD, **and**
3. FP per negative image does not rise at the shared threshold (the baseline's F1-optimal threshold for that fold
   and seed, applied to both arms).

| Arm | Model | imgsz |
|---|---|---|
| `baseline` | YOLO11n | 960 |
| `yolo11s` | YOLO11s | 960 |
| `yolo11s_1280` | YOLO11s | 1280 (optional; ~13 GPU-hours on its own) |

Folds: the 38 train+val deployments in 5 grouped folds (`canonical.partition(records, fold)`); each fold's frames are
scored by models trained on the other four. Test deployments never enter. Same recipe as every earlier arm
(60 epochs, patience 20, batch 8, Ultralytics default augmentation).

**Sessions (Kaggle stops a session at 12 h).** Session 1: `SEEDS = [42]` (~6 h). Session 2: attach session 1's output
(Add Input → Notebook Output), set `SEEDS = [43]`, run again: finished runs are reused, and section 6 then applies
the full rule. Each session's section 6 analyses everything finished so far.

**Inputs to attach:** `lobster-kit`; the original images (`UnderWater Lobster Detection`); for session 2, the output
of session 1. **GPU T4**, Internet on, **Save Version → Save & Run All**. Download `lobster_results.zip`.

**Output:** per-run predictions and reports (zipped), and each run's `best.pt` in `/kaggle/working/runs/` (not zipped;
needed later for the one locked test evaluation).
""")

md("## 1. Settings\nChange values here only. Everything below reads from these.")
code(r"""
import os
from pathlib import Path

SMOKE_TEST   = os.environ.get("LOBSTER_SMOKE") == "1"   # True = tiny fast run (results meaningless)

ARMS = {                      # arm -> (starting weights, imgsz)
    "baseline":     ("yolo11n.pt", 960),
    "yolo11s":      ("yolo11s.pt", 960),
    "yolo11s_1280": ("yolo11s.pt", 1280),
}
RUN_ARMS = ["baseline", "yolo11s"]   # add "yolo11s_1280" in a later session if quota allows
FOLDS    = [0, 1, 2, 3, 4]
SEEDS    = [42]                      # session 1: [42]; session 2: [43]
EPOCHS, PATIENCE, BATCH = 60, 20, 8

SESSION_HOURS = 11.0          # never start a run that would end after this many hours (Kaggle stops at 12 h)
EST_MINUTES = {"baseline": 30, "yolo11s": 50, "yolo11s_1280": 90}   # per run incl. scoring; measured 29 Oct:
                              # holdout runs took ~25 min (11n) and ~42 min (11s); 11s@1280 is a guess

INPUT = Path(os.environ.get("LOBSTER_INPUT", "/kaggle/input"))
WORK  = Path(os.environ.get("LOBSTER_WORK", "/kaggle/working"))
SCRATCH = Path(os.environ.get("LOBSTER_SCRATCH", "/tmp/lobster_scratch"))
SESSION_START = __import__("time").time()
""")

md("## 2. Install the pinned Ultralytics version")
code(r"""
import subprocess, sys
SCRATCH.mkdir(parents=True, exist_ok=True)
os.chdir(SCRATCH)   # Ultralytics downloads land here, not in the saved output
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
Same checks as the other notebooks. Folders from earlier runs are ignored except for this notebook's own
`confirmation_preds/` (section 4).""")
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
    if {"lobster_kit", "diffusion_enhanced", "confirmation_preds", "runs"} & set(Path(dirpath).parts):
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

sample = sorted(r["id"] for r in records if r["id"] in by_stem)[::10]
med = float(np.median([np.ptp(cv2.imread(str(by_stem[s]), cv2.IMREAD_REDUCED_COLOR_4).reshape(-1, 3).mean(0))
                       for s in sample]))
print(f"labelled images: median colour spread {med:.0f} (raw ~150, enhanced < 10)")
if med < 40:
    raise SystemExit("Our images look enhanced, not raw. Attach the original images.")

missing = [r["id"] for r in records if r["id"] not in by_stem]
if missing and not SMOKE_TEST:
    raise SystemExit(f"{len(missing)} canonical images not found, e.g. {missing[:3]}. Attach the original image dataset.")
records = [r for r in records if r["id"] in by_stem]
if SMOKE_TEST:   # a few frames per fold, every fold kept
    rnd = random.Random(0)
    pool = [r for r in records if r["split"] != "test"]
    rnd.shuffle(pool)
    keep = []
    for f in FOLDS:
        keep += [r for r in pool if r["fold"] == f][:10]
    records = keep
    FOLDS, SEEDS, EPOCHS, PATIENCE, BATCH = FOLDS[:2], [42, 43], 2, 2, 4
    ARMS = {k: (w, 320 if s == 960 else 416) for k, (w, s) in ARMS.items()}
    RUN_ARMS = ["baseline", "yolo11s", "yolo11s_1280"]
tags = lambda rid: set(conditions.get(rid, {}).get("tags", []))
FOLD_ROWS = {f: C.partition(records, f) for f in FOLDS}
for f in FOLDS:
    p = FOLD_ROWS[f]
    assert not {r["group"] for r in p["train"]} & {r["group"] for r in p["val"]}, f"fold {f}: group leak"
    assert not {r["id"] for r in p["train"] + p["val"]} & {r["id"] for r in p["test"]}, f"fold {f}: test leak"
    print(f"fold {f}: train {len(p['train'])} | val {len(p['val'])} ({len({r['group'] for r in p['val']})} deployments) "
          f"| red_lit val {sum('red_lit' in tags(r['id']) for r in p['val'])}")
""")

md("""## 4. Helpers and finished runs
A run is identified by `{arm}_f{fold}_s{seed}`. Its predictions on that fold's val frames go to
`confirmation_preds/`. Runs already finished, here or in an attached earlier session of this notebook, are reused;
an attached copy is used only if its metadata matches the arm's model and imgsz and the fold's frame list.""")
code(r"""
PRED_DIR = WORK / "confirmation_preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)
(WORK / "reports").mkdir(exist_ok=True)
label_text = lambda rid: (LABELS / f"{rid}.txt").read_text()
run_name = lambda arm, f, s: f"{arm}_f{f}_s{s}"

def fold_fingerprint(f):
    return hashlib.sha256(",".join(sorted(r["id"] for r in FOLD_ROWS[f]["val"])).encode()).hexdigest()[:16]

def make_view(name, train_rows, val_rows):
    root = SCRATCH / "views" / name
    if root.exists():
        shutil.rmtree(root)
    for split, rows in (("train", train_rows), ("val", val_rows)):
        (root / "images" / split).mkdir(parents=True); (root / "labels" / split).mkdir(parents=True)
        for r in rows:
            img = by_stem[r["id"]]
            (root / "images" / split / f"{r['id']}{img.suffix}").symlink_to(img)
            (root / "labels" / split / f"{r['id']}.txt").write_text(label_text(r["id"]))
    y = root / "data.yaml"
    y.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [lobster]\n")
    return y

def link_folder(name, rows):
    d = SCRATCH / name
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    for r in rows:
        (d / f"{r['id']}{by_stem[r['id']].suffix}").symlink_to(by_stem[r["id"]].resolve())
    return d

def find_finished(arm, f, s):
    # predictions for this run from this session or an attached earlier one; None if absent or not matching
    name = run_name(arm, f, s)
    for p in [PRED_DIR / f"{name}.jsonl", *sorted(INPUT.rglob(f"confirmation_preds/{name}.jsonl"))]:
        meta_p = p.with_suffix(".run.json")
        if p.exists() and meta_p.exists():
            m = json.loads(meta_p.read_text())
            if (m["model"], m["imgsz"]) == ARMS[arm] and m["fold_fingerprint"] == fold_fingerprint(f) \
                    and m["epochs"] == EPOCHS and m["canonical_fingerprint"] == summary["content_fingerprint"]:
                return p
            print(f"ignored {p}: settings differ")
    return None

def train_and_predict(arm, f, s):
    from ultralytics import YOLO
    model, imgsz = ARMS[arm]
    name, p = run_name(arm, f, s), FOLD_ROWS[f]
    t0 = time.time()
    res = YOLO(model).train(data=str(make_view(name, p["train"], p["val"])), epochs=EPOCHS, patience=PATIENCE,
                            imgsz=imgsz, batch=BATCH, seed=s, deterministic=True, device=DEVICE, workers=4,
                            cache="ram", project=str(SCRATCH / "runs"), name=name, exist_ok=True, plots=False,
                            verbose=False)
    keep = WORK / "runs" / name
    keep.mkdir(parents=True, exist_ok=True)
    for fn in ("weights/best.pt", "results.csv", "args.yaml"):
        if (Path(res.save_dir) / fn).exists():
            shutil.copy2(Path(res.save_dir) / fn, keep / Path(fn).name)
    train_min = (time.time() - t0) / 60
    out = PRED_DIR / f"{name}.jsonl"
    out.unlink(missing_ok=True); out.with_suffix(".meta.json").unlink(missing_ok=True)
    E.predict(keep / "best.pt", p["val"], link_folder(f"raw_val_f{f}", p["val"]), out, imgsz=imgsz, device=DEVICE)
    out.with_suffix(".run.json").write_text(json.dumps(dict(
        arm=arm, fold=f, seed=s, model=model, imgsz=imgsz, epochs=EPOCHS, patience=PATIENCE, batch=BATCH,
        train_minutes=round(train_min, 1), total_minutes=round((time.time() - t0) / 60, 1),
        val_images=len(p["val"]), fold_fingerprint=fold_fingerprint(f),
        canonical_fingerprint=summary["content_fingerprint"], ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), indent=2))
    shutil.rmtree(SCRATCH / "runs" / name, ignore_errors=True)
    shutil.rmtree(SCRATCH / "views" / name, ignore_errors=True)
    print(f"{name}: trained {train_min:.1f} min, total {(time.time() - t0) / 60:.1f} min")
    return out

import zipfile
def package():
    with zipfile.ZipFile(WORK / "lobster_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*PRED_DIR.glob("*"), *(WORK / "reports").glob("*"), *(WORK / "runs").glob("*/results.csv"),
                  *(WORK / "runs").glob("*/args.yaml")]:
            if p.is_file():
                z.write(p, p.relative_to(WORK))

finished = {(a, f, s): find_finished(a, f, s) for a in ARMS for f in FOLDS for s in [42, 43, 44]}
reused = sorted(run_name(*k) for k, v in finished.items() if v is not None)
print(f"finished runs found: {len(reused)}", reused)
for k, v in finished.items():   # keep a copy of reused predictions with this session's output
    if v is not None and v.parent != PRED_DIR:
        for suf in (".jsonl", ".meta.json", ".run.json"):
            if v.with_suffix(suf).exists():
                shutil.copy2(v.with_suffix(suf), PRED_DIR / v.with_suffix(suf).name)
        finished[k] = PRED_DIR / v.name
""")

md("""## 5. Train the missing runs
Order: seed, then fold, then arm, so every finished fold is a complete pair (baseline and challenger on the same
frames). A run is started only if it fits in `SESSION_HOURS`; whatever is left can be finished by a later session.
Results are packaged after every run.""")
code(r"""
todo = [(a, f, s) for s in SEEDS for f in FOLDS for a in RUN_ARMS if finished.get((a, f, s)) is None]
print(f"{len(todo)} runs to train:", [run_name(*t) for t in todo])
skipped = []
for a, f, s in todo:
    elapsed_h = (time.time() - SESSION_START) / 3600
    if not SMOKE_TEST and elapsed_h + EST_MINUTES[a] / 60 > SESSION_HOURS:
        skipped.append(run_name(a, f, s)); continue
    print(f"\n=== {run_name(a, f, s)}  (session {elapsed_h:.1f} h)")
    finished[(a, f, s)] = train_and_predict(a, f, s)
    package()
if skipped:
    print(f"\nNot started (time budget): {skipped}. Attach this run's output to a new session to finish them.")
""")

md("""## 6. Analysis: the pre-registered rule
Uses every finished run, whichever session made it. A challenger is compared with the baseline only on the
(fold, seed) pairs both have; the rule needs all 5 folds and at least 2 seeds each.""")
code(r"""
def evaluation(arm, f, s, rows=None):
    p = finished[(arm, f, s)]
    rows = rows if rows is not None else FOLD_ROWS[f]["val"]
    return E.Evaluation(rows, E.load_predictions(p), conditions)

def arm_dict(arm, pairs, rows_of=None):
    d = {}
    for f, s in pairs:
        d.setdefault(f, []).append(evaluation(arm, f, s, rows_of(f) if rows_of else None))
    return d

verdicts, all_reports = {}, {}
for b in [a for a in ARMS if a != "baseline"]:
    pairs = sorted((f, s) for (a, f, s), v in finished.items() if a == b and v is not None
                   and finished.get(("baseline", f, s)) is not None)
    if not pairs:
        continue
    folds_done = sorted({f for f, _ in pairs})
    seeds_per_fold = {f: sorted(s for g, s in pairs if g == f) for f in folds_done}
    if len({len(v) for v in seeds_per_fold.values()}) > 1:   # same seed count in every fold, so folds weigh equally
        n = min(len(v) for v in seeds_per_fold.values())
        pairs = [(f, s) for f in folds_done for s in seeds_per_fold[f][:n]]
        seeds_per_fold = {f: seeds_per_fold[f][:n] for f in folds_done}
    complete = len(folds_done) == 5 and all(len(v) >= 2 for v in seeds_per_fold.values())
    A, B = arm_dict("baseline", pairs), arm_dict(b, pairs)
    cmp = E.compare(A, B, n=2000)

    # Rule 2: recall@0.5fppi per condition slice (slices present in the finished folds)
    slices = {}
    for tag in E.TAGS:
        rows_of = lambda f, tag=tag: [r for r in FOLD_ROWS[f]["val"] if tag in tags(r["id"])]
        fl = [f for f in folds_done if rows_of(f)]
        if not fl:
            continue
        sp = [(f, s) for f, s in pairs if f in fl]
        c = E.compare(arm_dict("baseline", sp, rows_of), arm_dict(b, sp, rows_of), n=2000,
                      metrics={k: E.METRICS[k] for k in ("recall@0.5fppi", "ap50_95")})
        r = c["recall@0.5fppi"]
        sd = r["seed_sd_a"]
        slices[tag] = dict(images=sum(len(rows_of(f)) for f in fl), folds=fl, a=r["a"], b=r["b"], diff=r["diff"],
                           ci_low=r["ci_low"], ci_high=r["ci_high"], baseline_seed_sd=sd,
                           ok=None if r["diff"] is None or sd is None or np.isnan(sd) else bool(r["diff"] >= -sd),
                           ap50_95_diff=c["ap50_95"]["diff"])

    # Rule 3: FP per negative image at the baseline's F1 threshold for each (fold, seed)
    fp = []
    for f, s in pairs:
        ea, eb = evaluation("baseline", f, s), evaluation(b, f, s)
        thr = ea.choose_threshold("f1")
        fa = ea.at_threshold(thr)["fp_per_negative_image"]
        fb = eb.at_threshold(thr)["fp_per_negative_image"]
        if fa is not None and fb is not None:   # None: no empty frames in this fold's val
            fp.append(dict(fold=f, seed=s, threshold=thr, baseline=fa, challenger=fb))
    fp_a = float(np.mean([x["baseline"] for x in fp])) if fp else float("nan")
    fp_b = float(np.mean([x["challenger"] for x in fp])) if fp else float("nan")

    c = cmp["ap50_95"]
    rule1 = c["ci_low"] is not None and c["ci_low"] > 0
    rule2 = all(v["ok"] is not False for v in slices.values()) and any(v["ok"] is not None for v in slices.values())
    rule3 = bool(fp) and fp_b <= fp_a
    verdicts[b] = dict(complete=complete, folds=folds_done, seeds_per_fold=seeds_per_fold,
                       rule1_ci_above_0=rule1, rule2_no_slice_drop=rule2, rule3_fp_not_up=rule3,
                       adopt=bool(complete and rule1 and rule2 and rule3))
    all_reports[b] = dict(comparison=cmp, slices=slices, fp_per_negative=dict(per_run=fp, baseline=fp_a, challenger=fp_b),
                          verdict=verdicts[b])
    (WORK / "reports" / f"confirmation_{b}_vs_baseline.json").write_text(json.dumps(all_reports[b], indent=2,
                                                                                     default=float))

    print(f"\n### {b} vs baseline: folds {folds_done}, seeds/fold {[len(v) for v in seeds_per_fold.values()]}"
          f"{'' if complete else '  (INCOMPLETE: the rule needs 5 folds x 2 seeds)'}")
    for m in ("ap50_95", "ap50", "recall@0.5fppi", "recall@0.1fppi"):
        x = cmp[m]
        print(f"  {m:15s} baseline {x['a']:.3f} | {b} {x['b']:.3f} | diff {x['diff']:+.3f} "
              f"(95% CI {x['ci_low']:+.3f} to {x['ci_high']:+.3f}) | P(better) {x['prob_b_better']:.2f}"
              f" | seed SD {x['seed_sd_a']:.3f}/{x['seed_sd_b']:.3f}")
    print(f"  deployments where {b} is better: {cmp['groups_b_better']} / {len(cmp['per_group_ap50_95_diff'])}")
    print(f"  {'slice':13s} {'imgs':>5s} {'R@0.5 base':>10s} {b[:10]:>10s} {'diff':>7s} {'base SD':>7s}  ok")
    for t, v in slices.items():
        sd = "-" if v["baseline_seed_sd"] is None or np.isnan(v["baseline_seed_sd"]) else f"{v['baseline_seed_sd']:.3f}"
        fm = lambda x, f: "-" if x is None else format(x, f)
        print(f"  {t:13s} {v['images']:5d} {fm(v['a'], '10.3f'):>10s} {fm(v['b'], '10.3f'):>10s} "
              f"{fm(v['diff'], '+7.3f'):>7s} {sd:>7s}  {v['ok']}")
    print(f"  FP per negative image at the baseline's threshold: baseline {fp_a:.3f} | {b} {fp_b:.3f}")
    print(f"  RULE: (1) CI above 0: {rule1} | (2) no slice drop: {rule2} | (3) FP not up: {rule3} "
          f"-> ADOPT: {verdicts[b]['adopt']}")

(WORK / "reports" / "confirmation_summary.json").write_text(json.dumps(verdicts, indent=2, default=str))
package()
""")

md("## 7. Package results\nDownload `lobster_results.zip` from the Output panel and send it to Claude.")
code(r"""
package()
shutil.rmtree(SCRATCH, ignore_errors=True)
print("wrote", WORK / "lobster_results.zip", f"{(WORK / 'lobster_results.zip').stat().st_size/1e6:.1f} MB")
print("finished runs:", sorted(run_name(*k) for k, v in finished.items() if v is not None))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}})
out = Path(__file__).with_name("Lobster_Fold_Confirmation.ipynb")
nbf.write(nb, out)
print("cells", len(cells), "->", out)
