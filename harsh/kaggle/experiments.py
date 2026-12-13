"""Kaggle experiment management and honest detection evaluation."""
from pathlib import Path
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
import shutil
import time
import uuid
import numpy as np

def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def audit_work(work):
    import yaml
    from prepare_dataset import parse_labels, PATTERN
    work = Path(work)
    if json.loads((work/"status.json").read_text())["status"] != "ready":
        raise ValueError("Preparation has not completed.")
    rows = json.loads((work/"split_manifest.json").read_text())
    if len(rows) != 2105:
        raise ValueError("Expected all 2105 prepared images.")
    ids, hashes, owners = set(), set(), {}
    for r in rows:
        if r["image_id"] in ids or r["raw_pixel_sha256"] in hashes:
            raise ValueError("Duplicate image or content.")
        ids.add(r["image_id"]); hashes.add(r["raw_pixel_sha256"])
        split = r["split"]
        if split not in ("train","val","test"):
            raise ValueError("Unknown split.")
        match = PATTERN.fullmatch(r["image_id"])
        if match is None or match[1] != r["deployment"]:
            raise ValueError("Invalid deployment grouping.")
        if owners.setdefault(r["deployment"], split) != split:
            raise ValueError("Deployment leakage.")
        expected = work/"dataset/images"/split/(r["image_id"]+".png")
        if Path(r["processed"]).resolve() != expected.resolve() or not expected.is_file():
            raise ValueError("Prepared image path missing or inconsistent.")
        label = work/"dataset/labels"/split/(r["image_id"]+".txt")
        if label.read_text() != r["label_text"]:
            raise ValueError("Prepared labels changed.")
        if parse_labels(label.read_text(), r["image_id"]) != [tuple(b) for b in r["boxes"]]:
            raise ValueError("Manifest labels inconsistent.")
    for s in ("train","val","test"):
        subset = [r for r in rows if r["split"]==s]
        if not subset or not any(r["boxes"] for r in subset):
            raise ValueError(f"No positive examples in {s}.")
        for folder, ext in (("images",".png"),("labels",".txt")):
            found = {p.stem for p in (work/"dataset"/folder/s).glob("*"+ext)}
            if found != {r["image_id"] for r in subset}:
                raise ValueError("Stale or missing files in prepared split.")
    # Rebuild a verified dataset YAML so evaluation does not trust another path.
    data = work/"dataset"/"verified.yaml"
    data.write_text(yaml.safe_dump(dict(path=str((work/"dataset").resolve()),
        train="images/train", val="images/val", test="images/test", names={0:"lobster"})))
    return rows, data

BASE = dict(optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
            hsv_h=0.01, hsv_s=0.2, hsv_v=0.2, scale=0.2, translate=0.1)
CANDIDATES = [
    dict(name="baseline", **BASE),
    dict(name="lower_lr", **{**BASE, "lr0":0.0005}),
    dict(name="lighter_augmentation", **{**BASE, "hsv_s":0.1, "hsv_v":0.1, "scale":0.1}),
]

def train_candidate(work, candidate, epochs=50, batch=8, imgsz=960, device=0, trial=False):
    from ultralytics import YOLO
    import torch
    import importlib.metadata
    _, data = audit_work(work)
    work = Path(work)
    run = work/"experiments"/(candidate["name"]+"-"+uuid.uuid4().hex[:8])
    args = dict(data=str(data), epochs=epochs, batch=batch, imgsz=imgsz, device=device,
        workers=2, amp=True, cache=False, seed=42, deterministic=True,
        patience=epochs+1 if trial else 15, mosaic=0.0, close_mosaic=0,
        fliplr=0.5, flipud=0.0, degrees=0.0, mixup=0.0, plots=True,
        save=True, save_period=5, project=str(run.parent), name=run.name,
        exist_ok=True, **{k:v for k,v in candidate.items() if k!="name"})
    run.mkdir(parents=True)
    save_json(run/"experiment.json", dict(args=args, candidate=candidate, trial=trial,
        split_sha256=sha256(work/"split_manifest.json"),
        preprocessing_sha256=sha256(work/"preprocessing.json"),
        versions={p:importlib.metadata.version(p) for p in ("ultralytics","torch","numpy","opencv-python")}))
    for name in ("preprocessing.json","underwater_processing.py"):
        (run/"weights").mkdir(exist_ok=True)
        shutil.copy2(work/name,run/"weights"/name)
    save_json(run/"status.json",dict(status="running"))
    started = time.monotonic()
    try:
        model = YOLO("yolo11n.pt")  # Same pretrained initialization for every trial.
        model.train(**args)
        best = Path(model.trainer.save_dir)/"weights/best.pt"
        if not best.is_file():
            raise RuntimeError("Training did not produce best.pt.")
        # Rank completed candidates only on validation mAP50-95.
        metrics = YOLO(str(best)).val(data=str(data), split="val", imgsz=imgsz,
            batch=batch, device=device, workers=2, conf=0.001, iou=0.7,
            plots=True, project=str(run), name="validation", exist_ok=True)
        score = float(metrics.box.map)
        if not math.isfinite(score):
            raise RuntimeError("Non-finite validation score.")
        result = dict(candidate=candidate, best=str(best), run=str(run),
            val_map50_95=score, val_map50=float(metrics.box.map50),
            seconds=time.monotonic()-started, imgsz=imgsz, batch=batch)
        save_json(run/"result.json",result)
        save_json(run/"status.json",dict(status="completed"))
        return result
    except BaseException as exc:
        save_json(run/"status.json",dict(status="failed",error=str(exc)))
        raise
    finally:
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

def tune(work, epochs=8, batch=8, imgsz=960):
    results=[]
    for candidate in CANDIDATES:
        print("Trial:",candidate["name"],flush=True)
        result=train_candidate(work,candidate,epochs,batch,imgsz,trial=True)
        results.append(result)
        save_json(Path(work)/"tuning.json",results)
    # A short screening experiment is not proof of globally optimal parameters.
    return max(results,key=lambda r:r["val_map50_95"])["candidate"],results

def collect_predictions(best, rows, split, imgsz=960, device=0):
    from ultralytics import YOLO
    from tqdm.auto import tqdm
    model=YOLO(str(best))
    if set(model.names.values()) != {"lobster"}:
        raise ValueError("Checkpoint is not a single-class lobster detector.")
    records=[]
    for row in tqdm([r for r in rows if r["split"]==split], desc=split+" predictions"):
        result=model.predict(row["processed"],imgsz=imgsz,device=device,conf=0.001,
                             iou=0.7,max_det=300,verbose=False)[0]
        boxes=result.boxes
        pred=[] if boxes is None else [
            [*b,float(score)] for b,score in zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist())]
        w,h=row["width"],row["height"]
        truth=[[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h] for x,y,bw,bh in row["boxes"]]
        records.append(dict(image_id=row["image_id"],deployment=row["deployment"],split=split,
            width=w,height=h,source=row["source"],processed=row["processed"],truth=truth,predictions=pred))
    if not records: raise ValueError("Empty evaluation split.")
    return records

def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.0

def score_image(record, threshold, imgsz=960):
    gt=record["truth"]
    predictions=sorted([p for p in record["predictions"] if p[4]>=threshold],key=lambda p:-p[4])
    used=set()
    for p in predictions:
        choices=[(iou(p,g),j) for j,g in enumerate(gt) if j not in used]
        if choices:
            overlap,j=max(choices)
            if overlap>=0.5: used.add(j)
    small={j for j,g in enumerate(gt)
           if min(g[2]-g[0],g[3]-g[1])*imgsz/max(record["width"],record["height"])<32}
    return dict(image_id=record["image_id"],deployment=record["deployment"],tp=len(used),
        fp=len(predictions)-len(used),fn=len(gt)-len(used),small_tp=len(used&small),
        small_gt=len(small),negative=int(not gt),negative_fp=int(not gt and bool(predictions)))

def summarize(records, threshold, imgsz=960):
    per_image=[score_image(r,threshold,imgsz) for r in records]
    total={k:sum(r[k] for r in per_image) for k in ("tp","fp","fn","small_tp","small_gt","negative","negative_fp")}
    tp,fp,fn=total["tp"],total["fp"],total["fn"]
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else None
    return dict(**total,images=len(records),precision=precision,recall=recall,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
        small_recall=total["small_tp"]/total["small_gt"] if total["small_gt"] else None,
        negative_image_false_positive_rate=total["negative_fp"]/total["negative"] if total["negative"] else None,
        false_positives_per_image=fp/len(records) if records else None),per_image

def choose_threshold(records, imgsz=960):
    if not records or any(r["split"]!="val" for r in records):
        raise ValueError("Threshold selection requires validation data only.")
    grid=[]
    for threshold in (0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50,0.60,0.70):
        metrics,_=summarize(records,threshold,imgsz)
        grid.append(dict(threshold=threshold,**metrics))
    selected=max(grid,key=lambda r:(r["f1"],r["recall"] or 0,-r["threshold"]))
    return selected["threshold"],grid

def lock_selection(work, final):
    work=Path(work); rows,_=audit_work(work)
    dest=work/"evaluation"; dest.mkdir(exist_ok=True)
    fingerprint=dict(model_sha256=sha256(final["best"]),manifest_sha256=sha256(work/"split_manifest.json"),
        preprocessing_sha256=sha256(work/"preprocessing.json"),imgsz=final["imgsz"])
    path=dest/"selection.json"
    if path.exists():
        saved=json.loads(path.read_text())
        if saved["fingerprint"]!=fingerprint:
            raise ValueError("Existing selection belongs to another experiment. Use a new WORK directory.")
        return saved
    predictions=collect_predictions(final["best"],rows,"val",final["imgsz"])
    threshold,grid=choose_threshold(predictions,final["imgsz"])
    save_json(dest/"validation_predictions.json",predictions)
    save_json(dest/"threshold_search.json",grid)
    saved=dict(best=final["best"],threshold=threshold,imgsz=final["imgsz"],batch=final["batch"],
        nms_iou=0.7,matching_iou=0.5,fingerprint=fingerprint,
        small_definition="box shorter side <32px after scaling longest image side to imgsz",
        selection_rule="max validation F1 over fixed threshold grid")
    save_json(path,saved)
    return saved

def evaluate_test(work, selection):
    from ultralytics import YOLO
    work=Path(work); dest=work/"evaluation"
    rows,data=audit_work(work)
    if selection!=json.loads((dest/"selection.json").read_text()):
        raise ValueError("Use the saved locked selection.")
    expected=dict(model_sha256=sha256(selection["best"]),manifest_sha256=sha256(work/"split_manifest.json"),
        preprocessing_sha256=sha256(work/"preprocessing.json"),imgsz=selection["imgsz"])
    if expected!=selection["fingerprint"]: raise ValueError("Inputs changed after selection.")
    report_path=dest/"test_report.json"
    if report_path.exists(): return json.loads(report_path.read_text())
    predictions=collect_predictions(selection["best"],rows,"test",selection["imgsz"])
    operating,per_image=summarize(predictions,selection["threshold"],selection["imgsz"])
    by_deployment={}
    for dep in sorted({r["deployment"] for r in predictions}):
        by_deployment[dep]=summarize([r for r in predictions if r["deployment"]==dep],
            selection["threshold"],selection["imgsz"])[0]
    # AP is computed by the library, independently of the selected operating threshold.
    metrics=YOLO(selection["best"]).val(data=str(data),split="test",imgsz=selection["imgsz"],
        batch=selection["batch"],device=0,workers=2,conf=0.001,iou=0.7,
        plots=True,project=str(dest),name="test_curves",exist_ok=True)
    report=dict(map50=float(metrics.box.map50),map50_95=float(metrics.box.map),
        operating_threshold=selection["threshold"],operating_metrics=operating,
        by_deployment=by_deployment,small_definition=selection["small_definition"],
        note="Operating counts use confidence-ordered one-to-one matching at IoU 0.5; not COCO AP-small.")
    save_json(dest/"test_predictions.json",predictions)
    save_json(dest/"test_per_image.json",per_image)
    save_json(report_path,report)
    return report

def review_errors(work, count=6):
    import cv2
    import matplotlib.pyplot as plt
    work=Path(work); dest=work/"evaluation"
    selection=json.loads((dest/"selection.json").read_text())
    rows=json.loads((dest/"test_predictions.json").read_text())
    ranked=sorted(rows,key=lambda r:sum(score_image(r,selection["threshold"])[k] for k in ("fp","fn")),reverse=True)[:count]
    fig,axes=plt.subplots(len(ranked),2,figsize=(14,4*len(ranked)),squeeze=False)
    for i,r in enumerate(ranked):
        for j,key in enumerate(("source","processed")):
            frame=cv2.imread(r[key])
            if frame is None: raise ValueError(f"Image unavailable: {r[key]}")
            for b in r["truth"]:
                cv2.rectangle(frame,tuple(map(round,b[:2])),tuple(map(round,b[2:])),(0,255,0),2)
            for p in r["predictions"]:
                if p[4]>=selection["threshold"]:
                    cv2.rectangle(frame,tuple(map(round,p[:2])),tuple(map(round,p[2:4])),(0,0,255),2)
            axes[i,j].imshow(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            axes[i,j].set_title(("Raw" if j==0 else "Processed")+" | "+r["image_id"],fontsize=8)
            axes[i,j].axis("off")
    fig.suptitle("Largest errors: green = annotation; red = prediction")
    fig.tight_layout(rect=(0,0,1,.97))
    fig.savefig(dest/"error_review.jpg",dpi=100)
    return fig

def export_bundle(work, selection):
    work=Path(work)
    target=work/("model_bundle_"+uuid.uuid4().hex[:8]); target.mkdir()
    shutil.copy2(selection["best"],target/"best.pt")
    for name in ("preprocessing.json","underwater_processing.py","split_manifest.json","summary.json"):
        shutil.copy2(work/name,target/name)
    shutil.copytree(work/"evaluation",target/"evaluation")
    shutil.copy2(Path(__file__).with_name("predict_raw.py"),target/"predict_raw.py")
    run=Path(selection["best"]).parent.parent
    for name in ("experiment.json","results.csv","results.png","args.yaml"):
        if (run/name).exists(): shutil.copy2(run/name,target/name)
    if (work/"tuning.json").exists(): shutil.copy2(work/"tuning.json",target/"tuning.json")
    save_json(target/"inference_config.json",dict(confidence=selection["threshold"],
        imgsz=selection["imgsz"],iou=selection["nms_iou"],model_sha256=selection["fingerprint"]["model_sha256"]))
    (target/"requirements.txt").write_text("ultralytics==8.4.155\nopencv-python\nnumpy\n")
    (target/"README.txt").write_text(
        "Lobster detector. Apply the included processor exactly once to RAW input.\n"
        "Run: python predict_raw.py --image /path/to/raw.png --output annotated.jpg\n"
        "This bundle reports detection only; tracking/physical size are not evaluated.\n"
        "Confidence chosen on validation F1. Held-out test results are in evaluation/test_report.json.\n"
        "Test review is descriptive; do not tune on the held-out results.\n"
        "Preprocessing improvement requires a matched raw-baseline experiment.\n"
        "Image paths in split_manifest.json are provenance, not portable paths.\n")
    return Path(shutil.make_archive(str(target),"zip",target))
