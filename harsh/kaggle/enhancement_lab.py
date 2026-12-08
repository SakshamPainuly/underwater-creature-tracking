"""Deterministic green-cast experiments; also exposed as ordinary Kaggle cells.

Fusion is an adaptation inspired by Ancuti et al. (TIP 2018), not an exact
reproduction: bounded channel compensation, highlight-referenced balance,
LAB tone control, and contrast/saturation/exposure-weighted pyramids.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import ast
import inspect
import hashlib
import json
import platform
import tempfile
import time
import math
import re
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from tqdm.auto import tqdm

from underwater_processing import ProcessingConfig, preprocess_bgr
from prepare_dataset import discover, assign_splits


@dataclass(frozen=True)
class EnhancementConfig:
    version: str = "green-lab-v1"
    method: str = "fusion"
    compensation: float = 0.5
    max_gain: float = 4.0
    stretch: float = 0.5
    clahe_clip: float = 1.5
    clahe_mix: float = 0.3
    gamma: float = 0.85
    sharpen: float = 0.2
    levels: int = 5
    blend: float = 1.0
    denoise: bool = False
    black_threshold: int = 8

    def validate(self):
        if self.version != "green-lab-v1":
            raise ValueError("Unknown enhancement version")
        if self.method not in {"raw", "legacy", "balanced", "fusion"}:
            raise ValueError("Unknown enhancement method")
        bounds = {"compensation": (0, 1), "max_gain": (1, 6),
                  "stretch": (0, 1), "clahe_clip": (0.1, 4),
                  "clahe_mix": (0, 1), "gamma": (0.5, 1.5),
                  "sharpen": (0, 0.5), "blend": (0, 1)}
        for key, (lo, hi) in bounds.items():
            value = getattr(self, key)
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"Invalid {key}: {value}")
        if type(self.levels) is not int or not 1 <= self.levels <= 8:
            raise ValueError("levels must be an integer in [1, 8]")
        if type(self.black_threshold) is not int or not 0 <= self.black_threshold <= 32:
            raise ValueError("Invalid black_threshold")
        if type(self.denoise) is not bool:
            raise ValueError("denoise must be boolean")


def enhancement_profiles():
    """Fixed experimental settings, not empirically optimal hyperparameters."""
    return {
        "raw": EnhancementConfig(method="raw"),
        "current_preprocessing": EnhancementConfig(method="legacy"),
        "balanced_contrast": EnhancementConfig(method="balanced"),
        "fusion_mild": EnhancementConfig(),
        "fusion_stronger": EnhancementConfig(
            compensation=0.7, stretch=0.7, clahe_mix=0.45, gamma=0.75),
    }


def border_and_valid(frame, threshold=8):
    """Identify only near-black pixels connected to an edge; never crop."""
    dark = (frame.max(axis=2) <= threshold).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    edge_ids = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    border = (dark != 0) & np.isin(labels, edge_ids[edge_ids != 0])
    valid = (~border) & (frame.max(axis=2) > threshold)
    return border, valid


def compensate_channels(rgb, valid, strength):
    """Bounded transfer from green into weak R/B channels; not true-color recovery."""
    means = rgb[valid].mean(axis=0)
    result = rgb.copy()
    for channel in (0, 2):
        deficit = max(0.0, float(means[1] - means[channel]))
        result[..., channel] += strength * deficit * (1 - rgb[..., channel]) * rgb[..., 1]
    return np.clip(result, 0, 1)


def balance_channels(rgb, valid, max_gain):
    """Capped gains toward the strongest mean channel avoid darkening green first."""
    means = rgb[valid].mean(axis=0)
    gains = np.clip(means.max() / np.maximum(means, 0.01), 1, max_gain)
    result = rgb * gains
    # One common scale protects highlights without changing channel ratios.
    high = float(np.percentile(result[valid], 99.5))
    return np.clip(result / max(1.0, high), 0, 1)


def luminance_tone(rgb, valid, config):
    """Partial percentile stretch and mild LAB CLAHE; fixed image geometry."""
    lab = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    light = lab[..., 0].astype(np.float32) / 255
    low, high = np.percentile(light[valid], [1, 99])
    if high - low > 0.03:
        stretched = np.clip((light - low) / (high - low), 0, 1)
        light = (1 - config.stretch) * light + config.stretch * stretched
    light_u8 = np.rint(light * 255).astype(np.uint8)
    local = cv2.createCLAHE(config.clahe_clip, (8, 8)).apply(light_u8)
    lab[..., 0] = np.rint((1 - config.clahe_mix) * light_u8 + config.clahe_mix * local).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255


def fusion_weight(rgb):
    """Our adaptation uses contrast, saturation and well-exposedness, not saliency."""
    gray = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    contrast = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    saturation = rgb.std(axis=2)
    exposure = np.exp(-((gray - 0.5) ** 2) / (2 * 0.25 ** 2))
    return contrast + saturation + 0.25 * exposure + 1e-6


def multiscale_fuse(first, second, levels=5):
    """Laplacian image pyramids with Gaussian weights, including odd dimensions."""
    w1, w2 = fusion_weight(first), fusion_weight(second)
    weight = w1 / (w1 + w2)
    a, b, weights = [first.astype(np.float32)], [second.astype(np.float32)], [weight]
    for _ in range(levels - 1):
        if min(a[-1].shape[:2]) < 4:
            break
        a.append(cv2.pyrDown(a[-1]))
        b.append(cv2.pyrDown(b[-1]))
        weights.append(cv2.pyrDown(weights[-1]))
    merged = []
    for i in range(len(a) - 1):
        shape = (a[i].shape[1], a[i].shape[0])
        la = a[i] - cv2.pyrUp(a[i + 1], dstsize=shape)
        lb = b[i] - cv2.pyrUp(b[i + 1], dstsize=shape)
        merged.append(weights[i][..., None] * la + (1 - weights[i][..., None]) * lb)
    out = weights[-1][..., None] * a[-1] + (1 - weights[-1][..., None]) * b[-1]
    for layer in reversed(merged):
        out = cv2.pyrUp(out, dstsize=(layer.shape[1], layer.shape[0])) + layer
    return np.clip(out, 0, 1)


def enhance_bgr(frame, config=None, return_stages=False):
    """Return full-resolution uint8 BGR. Originals and bounding boxes stay unchanged."""
    config = config or EnhancementConfig()
    config.validate()
    if (frame is None or frame.dtype != np.uint8 or frame.ndim != 3
            or frame.shape[2] != 3 or min(frame.shape[:2]) < 1):
        raise ValueError("Expected a nonempty uint8 BGR image")
    stages = {"original": frame.copy()}
    border, valid = border_and_valid(frame, config.black_threshold)
    if config.method == "raw" or not valid.any():
        out = frame.copy()
    elif config.method == "legacy":
        out = preprocess_bgr(frame, ProcessingConfig())
    else:
        def record(name, rgb):
            bgr = cv2.cvtColor(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            bgr[border] = 0
            if return_stages:
                stages[name] = bgr
            return bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        compensated = compensate_channels(rgb, valid, config.compensation)
        record("channel_compensation", compensated)
        balanced = balance_channels(compensated, valid, config.max_gain)
        record("white_balance", balanced)
        toned = luminance_tone(balanced, valid, config)
        record("luminance_contrast", toned)
        if config.denoise:
            toned = cv2.bilateralFilter(toned, 5, 0.04, 2)
            record("optional_denoise", toned)
        gamma_branch = np.power(np.clip(toned, 0, 1), config.gamma)
        record("gamma_branch", gamma_branch)
        if config.method == "fusion":
            blurred = cv2.GaussianBlur(toned, (0, 0), 1)
            sharp_branch = np.clip(toned + config.sharpen * (toned - blurred), 0, 1)
            record("detail_branch", sharp_branch)
            corrected = multiscale_fuse(gamma_branch, sharp_branch, config.levels)
        else:
            corrected = gamma_branch
        out = record("final", (1 - config.blend) * rgb + config.blend * corrected)
    stages["final"] = out.copy()
    return (out, stages) if return_stages else out


def image_diagnostics(frame, valid):
    """Descriptive proxies only: these are NOT accuracy or true-color metrics."""
    if not valid.any():
        return {k: None for k in ("mean_brightness", "contrast_std", "green_ratio", "clipped_pct", "dark_pct")}
    pixels = frame[valid].astype(np.float32) / 255
    b, g, r = pixels.mean(axis=0)
    light = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[valid].astype(np.float32) / 255
    return dict(mean_brightness=float(light.mean()), contrast_std=float(light.std()),
                green_ratio=float(g / max(float((r + b) / 2), 1e-6)),
                clipped_pct=float(100 * (pixels.max(axis=1) >= 254 / 255).mean()),
                dark_pct=float(100 * (light <= 8 / 255).mean()))


def crop_bounds(frame, boxes, manual_roi=None):
    """Review smallest annotated lobster with context; negatives use center crop."""
    h, w = frame.shape[:2]
    if manual_roi is not None:
        if len(manual_roi) != 4 or not all(isinstance(v, (int, np.integer)) for v in manual_roi):
            raise ValueError("ROI must be four integer pixel coordinates")
        x1, y1, x2, y2 = manual_roi
    elif boxes:
        x, y, bw, bh = min(boxes, key=lambda box: box[2] * box[3])
        cw, ch = max(120, bw * w * 1.5), max(120, bh * h * 1.5)
        x1, y1, x2, y2 = int(x*w-cw/2), int(y*h-ch/2), int(x*w+cw/2), int(y*h+ch/2)
    else:
        x1, y1, x2, y2 = w//4, h//4, max(w//4+1, 3*w//4), max(h//4+1, 3*h//4)
    x1, y1, x2, y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("ROI does not intersect the image")
    return x1, y1, x2, y2


def select_review_rows(rows, count=6, preferred_stem=""):
    """Training/validation only; include a negative and diverse deployments."""
    pool = [r for r in rows if r["split"] in {"train", "val"}]
    if not pool:
        raise ValueError("No training/validation images for review")
    preferred = [r for r in pool if r["image_id"] == preferred_stem]
    negatives = [r for r in pool if r["background"]]
    positives = sorted([r for r in pool if not r["background"]],
                       key=lambda r: min(b[2] * b[3] for b in r["boxes"]))
    chosen, seen_ids, seen_groups = [], set(), set()
    for row in preferred + negatives[:1] + positives + pool:
        if row["image_id"] in seen_ids:
            continue
        if row["deployment"] in seen_groups and len(chosen) >= 2:
            continue
        chosen.append(row)
        seen_ids.add(row["image_id"])
        seen_groups.add(row["deployment"])
        if len(chosen) >= count:
            break
    return chosen


def compare_image(row, profiles, output_dir, manual_roi=None):
    """Save clean full-resolution outputs separately from human-review figures."""
    raw = cv2.imread(row["source"])
    if raw is None:
        raise ValueError(f"Cannot decode {row['source']}")
    target = Path(output_dir) / row["image_id"]
    target.mkdir(parents=True, exist_ok=False)
    _, valid = border_and_valid(raw)
    x1, y1, x2, y2 = crop_bounds(raw, row.get("boxes", []), manual_roi)
    fig, axes = plt.subplots(2, len(profiles), figsize=(5*len(profiles), 8), squeeze=False)
    records = []
    for i, (name, config) in enumerate(profiles.items()):
        started = time.perf_counter()
        out = enhance_bgr(raw, config)
        elapsed = time.perf_counter() - started
        if not cv2.imwrite(str(target / f"{name}.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError("Cannot save enhancement")
        for ax, image in ((axes[0,i],out), (axes[1,i],out[y1:y2,x1:x2])):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), interpolation="nearest")
            ax.axis("off")
        axes[0,i].set_title(name.replace("_", " "))
        axes[1,i].set_title("Same crop — no super-resolution")
        from matplotlib.patches import Rectangle
        h,w = raw.shape[:2]
        for x,y,bw,bh in row.get("boxes", []):
            axes[0,i].add_patch(Rectangle(((x-bw/2)*w,(y-bh/2)*h),bw*w,bh*h,
                                         fill=False,edgecolor="yellow",linewidth=1))
        records.append(dict(image_id=row["image_id"], profile=name,
                            seconds=elapsed, **image_diagnostics(out, valid)))
    label = "Yellow boxes = human annotations (not predictions)"
    fig.suptitle(row["image_id"] + "\n" + label, fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92))
    fig.savefig(target / "comparison.jpg", dpi=140)
    (target / "review.json").write_text(json.dumps({
        "source": row["source"], "split": row.get("split"),
        "raw_file_sha256": hashlib.sha256(Path(row["source"]).read_bytes()).hexdigest(),
        "boxes": row.get("boxes", []), "crop_xyxy": [x1,y1,x2,y2],
        "profiles": {k: asdict(v) for k,v in profiles.items()},
        "diagnostics": records}, indent=2))
    return fig, records


def show_enhancement_stages(raw, config):
    """Each branch's actual input/output is shown, not a misleading serial chain."""
    _, stages = enhance_bgr(raw, config, return_stages=True)
    pairs = [("Compensate weak channels", "original", "channel_compensation"),
             ("Balance channels", "channel_compensation", "white_balance"),
             ("Luminance and local contrast", "white_balance", "luminance_contrast")]
    base = "luminance_contrast"
    if config.denoise:
        pairs.append(("Optional denoise", base, "optional_denoise"))
        base = "optional_denoise"
    pairs.append(("Brightness branch", base, "gamma_branch"))
    if config.method == "fusion":
        pairs.append(("Detail branch (parallel)", base, "detail_branch"))
    pairs.append(("Final output (fusion combines both branches)", "original", "final"))
    pairs = [p for p in pairs if p[1] in stages and p[2] in stages]
    fig, axes = plt.subplots(len(pairs), 2, figsize=(14, 3.5*len(pairs)), squeeze=False)
    for i,(title,before,after) in enumerate(pairs):
        for j,key in enumerate((before,after)):
            axes[i,j].imshow(cv2.cvtColor(stages[key], cv2.COLOR_BGR2RGB))
            axes[i,j].set_title(title + (" — before" if j==0 else " — after"))
            axes[i,j].axis("off")
    fig.tight_layout()
    return fig


def definition_source(function):
    """Archive executed readable definitions for repeatable future inference."""
    try:
        return inspect.getsource(function)
    except (OSError, TypeError):
        from IPython import get_ipython
        shell = get_ipython()
        if shell is None:
            raise RuntimeError("Source unavailable: rerun definition cells in Kaggle")
        for text in reversed(shell.history_manager.input_hist_raw):
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in reversed(tree.body):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == function.__name__:
                    return ast.unparse(node) + "\n"
        raise RuntimeError(f"Rerun definition cell for {function.__name__}")


def archive_processor(destination):
    """Python is written only as an export; notebook execution uses visible cells."""
    definitions = (ProcessingConfig, preprocess_bgr, EnhancementConfig, border_and_valid,
                   compensate_channels, balance_channels, luminance_tone,
                   fusion_weight, multiscale_fuse, enhance_bgr)
    source = "from dataclasses import dataclass, asdict\nimport cv2\nimport numpy as np\n\n"
    source += "\n\n".join(definition_source(fn) for fn in definitions)
    Path(destination).write_text(source)


def export_enhanced_dataset(rows, destination_parent, profile_name, config):
    """Export one profile for all fixed splits; never resplit or overwrite sources."""
    config.validate()
    groups = {}
    for row in rows:
        if row["split"] not in {"train", "val", "test"}:
            raise ValueError("Invalid split")
        if groups.setdefault(row["deployment"], row["split"]) != row["split"]:
            raise ValueError("Deployment leakage")
    if set(groups.values()) != {"train", "val", "test"}:
        raise ValueError("Need nonempty train, val and test splits")
    parent = Path(destination_parent)
    parent.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="enhancement-dataset-", dir=parent))
    status = target / "status.json"
    status.write_text(json.dumps({"status": "preparing"}))
    try:
        archive_processor(target / "enhancement_processor.py")
        profile = {"name": profile_name, "config": asdict(config),
                   "processor_sha256": hashlib.sha256((target / "enhancement_processor.py").read_bytes()).hexdigest(),
                   "opencv": cv2.__version__, "numpy": np.__version__, "python": platform.python_version(),
                   "input": "original uint8 BGR, apply once", "labels": "unchanged YOLO coordinates"}
        (target / "enhancement_profile.json").write_text(json.dumps(profile, indent=2))
        manifest, hashes, identifiers = [], {}, set()
        for row in tqdm(rows, desc=f"Export {profile_name}", unit="image"):
            stem = row["image_id"]
            if stem in identifiers or Path(stem).name != stem:
                raise ValueError("Duplicate or unsafe image ID")
            identifiers.add(stem)
            raw = cv2.imread(row["source"])
            if raw is None:
                raise ValueError(f"Cannot decode {row['source']}")
            key = hashlib.sha256(str(raw.shape).encode()+raw.tobytes()).hexdigest()
            if key in hashes:
                raise ValueError(f"Duplicate image: {stem} and {hashes[key]}")
            hashes[key] = stem
            out = enhance_bgr(raw, config)
            if out.shape != raw.shape:
                raise ValueError("Image geometry changed")
            image = target / "dataset" / "images" / row["split"] / f"{stem}.png"
            label = target / "dataset" / "labels" / row["split"] / f"{stem}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise IOError(str(image))
            label.write_text(row["label_text"])
            manifest.append({**row, "processed": str(image), "raw_pixel_sha256": key,
                             "width": raw.shape[1], "height": raw.shape[0],
                             "profile": profile_name})
        (target / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
        (target / "dataset" / "lobster.yaml").write_text(yaml.safe_dump({
            "path": str(target / "dataset"), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {0: "lobster"}}))
        status.write_text(json.dumps({"status": "ready", "images": len(manifest)}))
        return target
    except Exception as error:
        status.write_text(json.dumps({"status": "failed", "error": str(error)}))
        raise
