"""Convert the Zenodo KSO European-lobster export (record 15755673) into a YOLO bbox package.

Usage: python tools/external_data/package_kso_zenodo.py <unzipped RFDETR_model/model_dataset> <out dir>
Polygons are converted to their enclosing box. All three source splits are kept together (they are
used only as extra *training* data; our own val/test are untouched). Empty label files stay empty
(frames the annotators marked as having no lobster).
"""
import hashlib, json, shutil, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists() and any(out.iterdir()):
    sys.exit(f"{out} is not empty")
(out / "images").mkdir(parents=True); (out / "labels").mkdir()
rows, n_obj, n_poly, n_neg = [], 0, 0, 0
for split in ("train", "valid", "test"):
    for img in sorted((src / split / "images").iterdir()):
        lab = src / split / "labels" / f"{img.stem}.txt"
        lines = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        boxes = []
        for l in lines:
            v = list(map(float, l[1:]))
            if len(v) == 4:
                boxes.append(v)
            else:
                xs, ys = v[0::2], v[1::2]
                x1, x2, y1, y2 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
                boxes.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]); n_poly += 1
        name = f"kso__{img.stem}"
        shutil.copy2(img, out / "images" / f"{name}{img.suffix}")
        (out / "labels" / f"{name}.txt").write_text("".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes))
        n_obj += len(boxes); n_neg += not boxes
        rows.append(dict(id=name, source_split=split, source_file=img.name, boxes=len(boxes),
                         sha256=hashlib.sha256(img.read_bytes()).hexdigest()))
(out / "data.yaml").write_text(f"path: .\ntrain: images\nval: images\nnc: 1\nnames: [lobster]\n")
meta = dict(
    name="kso_homarus_zenodo_15755673", species="Homarus gammarus (European lobster)",
    source="https://zenodo.org/records/15755673", file="RFDETR_model X.zip", md5="a2641c693318f5f842e070e55eb65f84",
    license="CC BY 4.0 (Zenodo record). Cite: Fiorina, Obst, Sundelöf, Ljungberg, Sande (2025).",
    setup="Mobius ActionCam 2 m above baited Carapax lobster pots, Western Sweden, 8-25 m, 720p resized to 640 wide by Roboflow",
    conversion="polygon -> enclosing bbox; class 'european lobster' -> 0 'lobster'; source splits merged",
    images=len(rows), objects=n_obj, from_polygons=n_poly, empty_frames=n_neg, rows=rows)
(out / "sources.json").write_text(json.dumps(meta, indent=1))
print({k: meta[k] for k in ("images", "objects", "from_polygons", "empty_frames")})
