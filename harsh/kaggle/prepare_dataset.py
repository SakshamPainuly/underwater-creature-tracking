"""Preparation for the already-extracted, 2105-image Kaggle dataset."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
import cv2
import yaml
from tqdm.auto import tqdm
from underwater_processing import ProcessingConfig, preprocess_bgr

PATTERN = re.compile(r"^(.+_\d{8})_GP\d+(?:scene|_)(\d+)$")

def parse_labels(text, name):
    boxes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed label: {name}")
        cls, x, y, w, h = map(float, parts)
        if cls != 0 or not all(math.isfinite(v) for v in (x,y,w,h)):
            raise ValueError(f"Invalid class or non-finite coordinates: {name}")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid coordinates: {name}")
        if min(x-w/2,y-h/2) < -1e-5 or max(x+w/2,y+h/2) > 1+1e-5:
            raise ValueError(f"Box outside image: {name}")
        if (x,y,w,h) in boxes:
            raise ValueError(f"Repeated box: {name}")
        boxes.append((x,y,w,h))
    return boxes

def discover(source):
    source = Path(source)
    def index(extension):
        result = {}
        for path in sorted(source.rglob("*" + extension)):
            if "__MACOSX" in path.parts or path.name.startswith("._"):
                continue
            if path.stem in result:
                raise ValueError(f"Duplicate filename: {path.name}")
            result[path.stem] = path
        return result
    images, labels = index(".png"), index(".txt")
    if len(images) != 2105 or len(labels) != 1864:
        raise ValueError(f"Expected 2105 PNGs and 1864 labels; found {len(images)}, {len(labels)}. Use the extracted dataset only.")
    if set(labels) - set(images):
        raise ValueError("Orphan label files found.")
    rows = []
    for stem, path in images.items():
        match = PATTERN.fullmatch(stem)
        if not match:
            raise ValueError(f"Unrecognized filename: {stem}")
        label = labels.get(stem)
        if "scene" in stem and label is None:
            raise ValueError(f"Set 100 label missing: {stem}")
        text = label.read_text() if label else ""
        boxes = parse_labels(text, stem)
        rows.append(dict(image_id=stem, source=str(path), deployment=match[1],
                         label_text=text, boxes=boxes, background=not bool(boxes),
                         negative_evidence=("Set 2000 documentation: remaining images do not have a lobster"
                                            if label is None else None)))
    if sum(r["background"] for r in rows) != 241:
        raise ValueError("Expected 241 background images.")
    return rows

def assign_splits(rows, seed=42):
    groups = sorted({r["deployment"] for r in rows})
    if len(groups) < 3:
        raise ValueError("At least three deployments are required.")
    random.Random(seed).shuffle(groups)
    n = max(1, round(len(groups) * .15))
    assignment = {g: "test" if i < n else "val" if i < 2*n else "train"
                  for i,g in enumerate(groups)}
    for row in rows:
        row["split"] = assignment[row["deployment"]]
    return assignment

def prepare(source, destination_parent, config=None, seed=42):
    config = config or ProcessingConfig()
    rows = discover(source)
    assignment = assign_splits(rows, seed)
    parent = Path(destination_parent)
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="lobster-processed-", dir=parent))
    (work / "preprocessing.json").write_text(json.dumps(config.to_dict(), indent=2))
    (work / "status.json").write_text('{"status": "preparing"}')
    hashes = {}
    sizes = []
    try:
        for row in tqdm(rows, desc="Validate and preprocess", unit="image"):
            raw = cv2.imread(row["source"])
            if raw is None:
                raise ValueError(f"Cannot decode {row['source']}")
            h,w = raw.shape[:2]
            key = hashlib.sha256(f"{h}:{w}:".encode() + raw.tobytes()).hexdigest()
            if key in hashes:
                raise ValueError(f"Identical images: {hashes[key]} and {row['image_id']}. Resolve before training.")
            hashes[key] = row["image_id"]
            row.update(width=w, height=h, raw_pixel_sha256=key)
            sizes.extend(min(bw*w, bh*h) for _,_,bw,bh in row["boxes"])
            out = preprocess_bgr(raw, config)
            if out.shape != raw.shape:
                raise ValueError("Preprocessing changed geometry.")
            image_dir = work / "dataset" / "images" / row["split"]
            label_dir = work / "dataset" / "labels" / row["split"]
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            target = image_dir / (row["image_id"] + ".png")
            if not cv2.imwrite(str(target), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise IOError(f"Could not save {target}")
            (label_dir / (row["image_id"] + ".txt")).write_text(row["label_text"])
            row["processed"] = str(target)
        summary = {
            "images": len(rows), "backgrounds": sum(r["background"] for r in rows),
            "deployments": len(assignment),
            "split_counts": dict(Counter(r["split"] for r in rows)),
            "backgrounds_per_split": dict(Counter(r["split"] for r in rows if r["background"])),
            "min_box_short_side_pixels": min(sizes),
            "exact_duplicate_images": 0,
            "seed": seed, "preprocessing": config.to_dict()
        }
        (work / "split_manifest.json").write_text(json.dumps(rows, indent=2))
        (work / "summary.json").write_text(json.dumps(summary, indent=2))
        data_yaml = work / "dataset" / "lobster.yaml"
        data_yaml.write_text(yaml.safe_dump({
            "path": str(work / "dataset"), "train": "images/train",
            "val": "images/val", "test": "images/test", "names": {0: "lobster"}
        }))
        shutil.copy2(Path(__file__).with_name("underwater_processing.py"), work / "underwater_processing.py")
        (work / "status.json").write_text('{"status": "ready"}')
        return work, rows, summary
    except Exception as exc:
        (work / "status.json").write_text(json.dumps({"status": "failed", "error": str(exc)}))
        raise

def preview(rows, count=6):
    import matplotlib.pyplot as plt
    chosen, seen = [], set()
    # Include a background, then sample different deployments.
    ordered = sorted(rows, key=lambda r: (not r["background"], r["image_id"]))
    for row in ordered:
        if row["deployment"] not in seen:
            chosen.append(row); seen.add(row["deployment"])
        if len(chosen) >= count:
            break
    fig, axes = plt.subplots(len(chosen), 2, figsize=(15, 4*len(chosen)), squeeze=False)
    for i,row in enumerate(chosen):
        for j,key in enumerate(("source", "processed")):
            frame = cv2.imread(row[key]); h,w = frame.shape[:2]
            for x,y,bw,bh in row["boxes"]:
                cv2.rectangle(frame, (round((x-bw/2)*w),round((y-bh/2)*h)),
                              (round((x+bw/2)*w),round((y+bh/2)*h)), (0,255,255), 2)
            axes[i,j].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axes[i,j].set_title(("Raw" if j==0 else "Processed") + " — " + row["image_id"], fontsize=8)
            axes[i,j].axis("off")
    plt.tight_layout()
    return fig

def preview_stages(rows, count=3):
    """Show each operation's immediate input/output for selected raw images."""
    import matplotlib.pyplot as plt
    chosen = []
    seen = set()
    # One confirmed background plus positives from distinct deployments.
    candidates = [next(r for r in rows if r["background"])]
    candidates += [r for r in rows if not r["background"]]
    for row in candidates:
        if row["deployment"] not in seen:
            chosen.append(row); seen.add(row["deployment"])
        if len(chosen) == count:
            break
    figures = []
    switches = [
        ("Border masking", "mask_border"),
        ("White balance", "white_balance"),
        ("Mild denoising", "denoise"),
        ("CLAHE contrast", "clahe"),
    ]
    for row in chosen:
        raw = cv2.imread(row["source"])
        if raw is None:
            raise ValueError(row["source"])
        flags = {key: False for _,key in switches}
        previous = raw.copy()
        fig, axes = plt.subplots(5, 2, figsize=(16, 18))
        for i,(title,key) in enumerate(switches):
            flags[key] = True
            current = preprocess_bgr(raw, ProcessingConfig(**flags))
            for j,(frame,label) in enumerate(((previous,"Before"),(current,"After"))):
                axes[i,j].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                axes[i,j].set_title(f"{title}: {label}")
                axes[i,j].axis("off")
            previous = current
        for j,(frame,title) in enumerate(((raw,"Original"),(previous,"Final processed"))):
            axes[4,j].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axes[4,j].set_title(title)
            axes[4,j].axis("off")
        fig.suptitle(row["image_id"] + (" — background" if row["background"] else " — labeled lobster"))
        fig.tight_layout(rect=(0,0,1,.97))
        figures.append(fig)
    return figures

