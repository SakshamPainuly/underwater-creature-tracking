"""Dataset discovery, validation, archive extraction, manifests, and splits.

Legacy: superseded by `canonical.py` (deployment split canonical-v1, audited
labels canonical-v2). The hash split below differs from canonical-v1 and this
module treats every unlabelled Set 2000 frame as negative, which the annotation
audit showed is often wrong. Use `python -m underwater_lobster.canonical` instead.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import hashlib, json, re, shutil
from .config import DATA_ROOT, ARTIFACT_ROOT, write_json

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
FRAME_RE = re.compile(r"^(?P<deployment>.+?)(?:scene)?(?P<frame>\d{5,})$")

def deployment_key(stem: str) -> str:
    m = FRAME_RE.match(stem)
    return m.group("deployment") if m else stem.rsplit("_", 1)[0]

SET2000_IMAGES = "batch_2 (2k - imgOnly)"
SET2000_LABELS = "batch_2_2k_labels"

def extract_set2000(root=DATA_ROOT, out=ARTIFACT_ROOT / "cache" / "set2000") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    src = root / "Set 2000"
    for archive in sorted(src.glob("*.zip")):
        with ZipFile(archive) as z:
            for member in z.infolist():
                if not member.filename.lower().endswith((".png", ".jpg", ".jpeg", ".txt")): continue
                name = Path(member.filename).name
                target = out / name
                if not target.exists():
                    target.write_bytes(z.read(member))
    return out

def _records(folder: Path, source: str, label_dir: Path | None = None):
    for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS):
        label = (label_dir / image.name).with_suffix(".txt") if label_dir else image.with_suffix(".txt")
        # Set 2000 labels may be in the extracted cache and Set 100 labels beside images.
        # The project document explicitly defines Set 2000 images without a
        # matching label file as frames with no lobster.
        status = "negative" if source == "set2000" else "unlabeled"
        boxes, errors = [], []
        if label.exists():
            status = "negative"
            for line_no, line in enumerate(label.read_text(errors="replace").splitlines(), 1):
                if not line.strip(): continue
                fields = line.split()
                if len(fields) != 5:
                    errors.append(f"line {line_no}: expected 5 fields"); continue
                try:
                    cls, x, y, w, h = int(fields[0]), *map(float, fields[1:])
                    if cls != 0 or not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                        errors.append(f"line {line_no}: invalid class/box")
                    else: boxes.append({"class_id": cls, "x": x, "y": y, "w": w, "h": h})
                except ValueError: errors.append(f"line {line_no}: non-numeric value")
            if boxes: status = "positive"
        yield {
            "image_id": image.stem, "image_path": str(image),
            "label_path": str(label) if label.exists() else None,
            "source": source, "deployment_id": deployment_key(image.stem),
            "source_video": image.stem.rsplit("_", 1)[0],
            "frame_index": image.stem.rsplit("_", 1)[-1],
            "label_status": status, "has_lobster": bool(boxes) if status != "unlabeled" else None,
            "negative_evidence": "Set 2000 project documentation" if source == "set2000" and not label.exists() else None,
            "boxes": boxes, "validation_errors": errors,
        }

def build_manifest(root=DATA_ROOT, out=ARTIFACT_ROOT / "manifests"):
    set2000 = root / "Set 2000"
    if (set2000 / SET2000_IMAGES).is_dir():
        # Current layout: unpacked image and label folders side by side.
        set2000_records = _records(set2000 / SET2000_IMAGES, "set2000", set2000 / SET2000_LABELS)
    else:
        set2000_records = _records(extract_set2000(root, ARTIFACT_ROOT / "cache" / "set2000"), "set2000")
    if not (root / "Set 100").is_dir():
        raise FileNotFoundError(f"Set 100 not found under {root}")
    records = list(_records(root / "Set 100", "set100")) + list(set2000_records)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "images.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in records: f.write(json.dumps(r) + "\n")
    summary = Counter((r["source"], r["label_status"]) for r in records)
    write_json(out / "summary.json", {"records": len(records), "statuses": {"/".join(k): v for k,v in summary.items()}})
    return path

def load_manifest(path=ARTIFACT_ROOT / "manifests" / "images.jsonl"):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def make_splits(manifest=None, out=ARTIFACT_ROOT / "splits", seed=42):
    records = load_manifest(manifest) if manifest else load_manifest()
    groups = defaultdict(list)
    for r in records: groups[r["deployment_id"]].append(r)
    keys = sorted(groups)
    # deterministic hash assignment keeps split membership stable as records are added
    split = {k: ("test" if int(hashlib.sha1(f"{seed}:{k}".encode()).hexdigest()[:8], 16) % 10 < 2 else "val" if int(hashlib.sha1(f"{seed}:{k}".encode()).hexdigest()[8:16], 16) % 10 < 2 else "train") for k in keys}
    out.mkdir(parents=True, exist_ok=True)
    result = {name: [r for r in records if split[r["deployment_id"]] == name] for name in ("train", "val", "test")}
    for name, rows in result.items(): write_json(out / f"{name}.json", rows)
    write_json(out / "groups.json", split)
    return result

def inspect_dataset():
    path = build_manifest()
    rows = load_manifest(path)
    sizes = Counter(r["label_status"] for r in rows)
    errors = sum(bool(r["validation_errors"]) for r in rows)
    return {"manifest": str(path), "records": len(rows), "status_counts": dict(sizes), "invalid_records": errors, "deployments": len({r["deployment_id"] for r in rows})}
