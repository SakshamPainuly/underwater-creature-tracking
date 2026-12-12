"""Image detection inside the live app: the team's DeepSight detector as a Flask blueprint, one species per model set.

All detection logic is the friend's package, unchanged, in src/detect (models, validated "sweet spot"
settings, ground-truth matching, drawing). Species, models and sample folders come from
configs/gui_species.json. Both are read from the exported GUI bundle in tritonia/live/detector when it is
there (lobster E027, E001 and Tritonia sea slug E010), else from this repository (lobster). This file only
turns them into JSON endpoints for the Image detector tab of static/index.html. Nothing is written to disk:
exports are built in the browser.

Two per-species keys are read here on top of the package's format (it ignores unknown keys):
  models[].classes_to_show  class ids to keep (E010 has an unused class 0 'lobster' slot)
  match                     {"kind": "point", "px": 10} to count agreement by box centre distance, the rule a
                            point-labelled species was scored with, instead of box IoU
"""
from __future__ import annotations

import base64
import io
import json
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, jsonify, request


def detector_root(bundle: Path) -> Path:
    """The exported GUI bundle if present, else this repository: the bundle is not in git, src/detect is."""
    return bundle if (bundle / "src" / "detect").is_dir() else Path(__file__).resolve().parents[3]


DETECTOR_ROOT = detector_root(Path(__file__).resolve().parent / "detector")
# Preprocessed copies of sample images, matched by filename: Harsh's DM_underwater diffusion enhancement
# (same pixel grid as the originals, so the original label files still apply). Lobster frames only.
PREPROCESSED_DIR = DETECTOR_ROOT / "samples" / "lobster" / "preprocessed" / "diffusion"
PREPROCESSED_NAME = "DM_underwater diffusion enhancement"
NO_SAMPLES = "not available here: upload an image, or export the GUI bundle for samples"
sys.path.insert(0, str(DETECTOR_ROOT / "src"))

from detect import (  # noqa: E402  (path setup must precede the import)
    IOU_SOURCE,
    MATCH_IOU_SOURCE,
    SPECIES_CONFIG,
    DetectError,
    detect,
    detections_csv_rows,
    draw_detections,
    draw_ground_truth,
    list_folder_images,
    load_ground_truth,
    load_model,
    load_species,
    match_detections,
    recorded_scores,
    resolve_weights,
    sweet_spot_for,
    to_yolo_lines,
)

MAX_UPLOAD_BYTES = 40 * 1024 * 1024
UPLOAD_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMGSZ_CHOICES = (320, 480, 640, 960, 1280)
JPEG_QUALITY = 88
LIMITS = {"conf": (0.01, 0.99), "iou": (0.1, 0.95), "match_iou": (0.1, 0.95)}

bp = Blueprint("detector", __name__, url_prefix="/api/detector")
_lock = threading.Lock()  # one CPU detection at a time; the slug engine keeps its own device


@lru_cache(maxsize=1)
def _all_species():
    return load_species()


@lru_cache(maxsize=1)
def _extras() -> dict:
    """The two extra per-species keys (see module docstring), from the raw config file."""
    raw = json.loads(Path(SPECIES_CONFIG).read_text(encoding="utf-8"))
    out = {}
    for s in raw["species"]:
        classes = {m["id"]: tuple(m["classes_to_show"]) for m in s.get("models", []) if m.get("classes_to_show")}
        out[s["key"]] = {"classes": classes, "match": s.get("match") or {"kind": "iou"}}
    return out


def _species(key: str | None):
    species = _all_species()
    if not key:
        return species[0]
    for s in species:
        if s.key == key:
            return s
    raise ValueError(f"unknown species {key!r}")


@lru_cache(maxsize=4)
def _model(path: str):
    return load_model(path)


@lru_cache(maxsize=8)
def _sweet(path: str, mtime: float):
    return sweet_spot_for(path)


def _model_entry(choice) -> dict:
    """What the browser needs to show one model and start its sliders at the validated values."""
    out = {"id": choice.experiment_id, "label": choice.label, "description": choice.description,
           "scores": choice.scores_note or recorded_scores(choice.experiment_id).caption(), "present": False}
    try:
        path = resolve_weights(choice.weights)
    except DetectError:
        out["missing"] = choice.weights.as_posix()
        return out
    spot = _sweet(str(path), path.stat().st_mtime)
    out.update(present=True, size_mb=round(path.stat().st_size / 1e6, 1), recognised=spot.experiment_id,
               sweet={"conf": spot.conf, "iou": spot.iou, "imgsz": spot.imgsz, "match_iou": spot.match_iou},
               conf_source=spot.conf_source, imgsz_source=spot.imgsz_source)
    return out


@lru_cache(maxsize=1)
def _preprocessed() -> dict[str, Path]:
    """Filename -> preprocessed copy. Empty when the folder is absent (the toggle then stays hidden)."""
    if not PREPROCESSED_DIR.is_dir():
        return {}
    return {p.name: p for p in sorted(PREPROCESSED_DIR.iterdir()) if p.suffix.lower() in UPLOAD_TYPES}


def _sources(species) -> list[dict]:
    out = []
    pre = _preprocessed()
    for i, src in enumerate(species.sources):
        try:
            names = [p.name for p in list_folder_images(src.name)] if src.kind == "folder" else []
            error = "" if src.kind == "folder" else NO_SAMPLES
        except DetectError as exc:
            names, error = [], str(exc)
        out.append({"index": i, "label": src.label, "note": src.note, "held_out": src.held_out,
                    "images": names, "preprocessed": [n for n in names if n in pre], "error": error})
    return out


def _number(form, key: str, default: float) -> float:
    value = float(form.get(key, default))
    lo, hi = LIMITS[key]
    if not lo <= value <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return value


def _choice(species, model_id: str):
    for m in species.models:
        if m.experiment_id == model_id:
            return m
    raise ValueError(f"unknown model {model_id!r}")


def _open_image(species, form, files):
    """(PIL image, display name, label path or None, preprocessed?). Uploads are read in memory, never saved.

    With preprocessed=1 the detector sees the preprocessed copy, while ground truth is still read
    for the original path: the copy has the same size and pixel grid.
    """
    from PIL import Image

    upload = files.get("file")
    if upload is not None and upload.filename:
        if Path(upload.filename).suffix.lower() not in UPLOAD_TYPES:
            raise ValueError("upload a png, jpg, bmp or tif image")
        data = upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("image is larger than 40 MB")
        if form.get("preprocessed") == "1":
            raise ValueError("uploads have no preprocessed copy")
        return Image.open(io.BytesIO(data)), Path(upload.filename).name, None, False
    sources = species.sources
    index = int(form.get("source", -1))
    if not 0 <= index < len(sources) or sources[index].kind != "folder":
        raise ValueError("unknown image source")
    by_name = {p.name: p for p in list_folder_images(sources[index].name)}
    path = by_name.get(form.get("image", ""))
    if path is None:
        raise ValueError("unknown image")  # only names listed by the server, so no path tricks
    if form.get("preprocessed") == "1":
        copy = _preprocessed().get(path.name)
        if copy is None:
            raise ValueError(f"no preprocessed copy of {path.name}")
        image = Image.open(copy)
        if image.size != Image.open(path).size:
            raise ValueError("the preprocessed copy has a different size, so its labels would not line up")
        return image, path.name, path, True
    return Image.open(path), path.name, path, False


def _jpeg_data_url(image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _point_counts(dets, truth, px: float) -> dict:
    """Agree / extra / missed by box centre distance, highest confidence first, one-to-one."""
    centre = lambda b: ((b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2)  # noqa: E731
    free = list(range(len(truth)))
    agree = 0
    for d in sorted(dets, key=lambda d: -d.confidence):
        dx, dy = centre(d)
        near = [(math.dist((dx, dy), centre(truth[t])), t) for t in free]
        best = min(near, default=None)
        if best and best[0] <= px:
            free.remove(best[1])
            agree += 1
    return {"agree": agree, "extra": len(dets) - agree, "missed": len(free)}


def _panel(exp_id, dets, truth, settings, image, show_truth, show_conf, match_iou, match_rule) -> dict:
    canvas = draw_ground_truth(image, truth) if truth and show_truth else image
    canvas = draw_detections(canvas, dets, show_confidence=show_conf)
    counts = {"detections": len(dets)}
    if truth is not None:
        if match_rule.get("kind") == "point":
            counts.update(_point_counts(dets, truth, float(match_rule.get("px", 10))))
        else:
            m = match_detections(dets, truth, iou_threshold=match_iou)
            counts.update(agree=len(m.matched), extra=len(m.unmatched_detections), missed=len(m.unmatched_truth))
    return {"model": exp_id, "image": _jpeg_data_url(canvas), "counts": counts, "settings": settings,
            "confidences": [round(d.confidence, 4) for d in dets]}


def _run(species, choice, image, conf, iou, imgsz):
    path = resolve_weights(choice.weights)
    with _lock:
        dets = detect(_model(str(path)), image, conf=conf, iou=iou, imgsz=imgsz)
    keep = _extras()[species.key]["classes"].get(choice.experiment_id)
    return [d for d in dets if d.class_id in keep] if keep else dets


@bp.get("/config")
def config():
    try:
        species = _species(request.args.get("species"))
        return jsonify(key=species.key, label=species.label, icon=species.icon, animal=species.animal,
                       species=[{"key": s.key, "label": s.label, "icon": s.icon} for s in _all_species()],
                       models=[_model_entry(m) for m in species.models], sources=_sources(species),
                       limitations=list(species.limitations), imgsz_choices=list(IMGSZ_CHOICES),
                       iou_source=IOU_SOURCE, match_iou_source=MATCH_IOU_SOURCE,
                       match=_extras()[species.key]["match"], preprocessed_name=PREPROCESSED_NAME,
                       weights_dir=str(DETECTOR_ROOT / "weights"))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except DetectError as exc:
        return jsonify(error=str(exc)), 500


@bp.post("/detect")
def run_detect():
    form, files = request.form, request.files
    try:
        species = _species(form.get("species"))
        choice = _choice(species, form.get("model", ""))
        conf, iou, match_iou = _number(form, "conf", 0.25), _number(form, "iou", 0.7), _number(form, "match_iou", 0.5)
        imgsz = int(form.get("imgsz", 640))
        if imgsz not in IMGSZ_CHOICES:
            raise ValueError(f"imgsz must be one of {IMGSZ_CHOICES}")
        show_truth, show_conf = form.get("show_truth") == "1", form.get("show_conf") == "1"
        compare = _choice(species, form["compare"]) if form.get("compare") else None
        image, name, path, preprocessed = _open_image(species, form, files)
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400
    except DetectError as exc:
        return jsonify(error=str(exc)), 404

    try:
        truth = load_ground_truth(path, image.width, image.height) if path and "images" in path.parts else None
        truth_error = ""
    except DetectError as exc:  # a malformed label file must be visible, not silently ignored
        truth, truth_error = None, str(exc)

    rule = _extras()[species.key]["match"]
    try:
        dets = _run(species, choice, image, conf, iou, imgsz)
        panels = [_panel(choice.experiment_id, dets, truth, {"conf": conf, "imgsz": imgsz}, image,
                         show_truth, show_conf, match_iou, rule)]
        if compare is not None:  # second model at its own validated settings, never the sliders'
            cpath = resolve_weights(compare.weights)
            spot = _sweet(str(cpath), cpath.stat().st_mtime)
            cdets = _run(species, compare, image, spot.conf, spot.iou, spot.imgsz)
            panels.append(_panel(compare.experiment_id, cdets, truth, {"conf": spot.conf, "imgsz": spot.imgsz},
                                 image, show_truth, show_conf, match_iou, rule))
    except DetectError as exc:
        return jsonify(error=str(exc)), 500

    return jsonify(name=name, preprocessed=preprocessed, width=image.width, height=image.height, panels=panels,
                   truth=None if truth is None else len(truth), truth_error=truth_error,
                   rows=detections_csv_rows(dets, name, conf, imgsz),
                   yolo="\n".join(to_yolo_lines(dets, image.width, image.height)) + "\n")
