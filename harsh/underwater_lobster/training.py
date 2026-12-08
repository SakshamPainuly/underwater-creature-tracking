"""YOLO training setup driven by the validated deployment-aware split manifests."""
from pathlib import Path
import json
import importlib.metadata
from .config import ARTIFACT_ROOT, write_json

def select_device(device="auto"):
    if device != "auto": return device
    import torch
    if torch.cuda.is_available(): return "0"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def materialize_yolo_view():
    manifest_dir = ARTIFACT_ROOT / "manifests"
    split_dir = ARTIFACT_ROOT / "splits"
    view = ARTIFACT_ROOT / "yolo_dataset"
    for split in ("train", "val", "test"):
        (view / "images" / split).mkdir(parents=True, exist_ok=True)
        (view / "labels" / split).mkdir(parents=True, exist_ok=True)
        rows = json.loads((split_dir / f"{split}.json").read_text())
        for row in rows:
            image = Path(row["image_path"])
            if row["label_status"] not in ("positive", "negative"):
                raise ValueError(f"Ineligible dataset record: {row['image_id']}")
            label = Path(row["label_path"]) if row.get("label_path") else None
            # Symlinks keep the raw dataset immutable and avoid duplicating gigabytes.
            image_link = view / "images" / split / image.name
            if not image_link.exists(): image_link.symlink_to(image.resolve())
            label_link = view / "labels" / split / f"{image.stem}.txt"
            if label and label.exists() and not label_link.exists(): label_link.symlink_to(label.resolve())
            elif not label_link.exists(): label_link.write_text("")
    yaml = view / "lobster.yaml"
    yaml.write_text("\n".join([
        f"path: {view.resolve()}", "train: images/train", "val: images/val", "test: images/test", "nc: 1", "names: [lobster]", ""
    ]))
    return yaml

def train(model="yolo11n.pt", epochs=50, imgsz=960, batch=2, device="auto", dry_run=False):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is required. Run: python -m pip install ultralytics") from exc
    yaml = materialize_yolo_view()
    out = ARTIFACT_ROOT / "training"; out.mkdir(parents=True, exist_ok=True)
    selected_device = select_device(device)
    config = {"model":model, "epochs":epochs, "imgsz":imgsz, "batch":batch, "device":selected_device, "data":str(yaml), "versions": {p: importlib.metadata.version(p) for p in ("torch", "ultralytics", "numpy")}}
    write_json(out / "training_config.json", config)
    if dry_run: return out / "training_config.json", None
    net = YOLO(model)
    results = net.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=selected_device, project=str(out), name="lobster_detector", exist_ok=True, pretrained=True, patience=15, workers=0, cache=False, plots=True, amp=selected_device not in ("cpu", "mps"), mosaic=0.0)
    best = out / "lobster_detector" / "weights" / "best.pt"
    return best, results
