"""Preview sheets for an augmented set: pasted images (pasted boxes magenta), close-ups, water beside originals.

    python tools/augmentation/make_previews.py <augmented dir with paste/ and water/> <original images dir> <out dir> <prefix>
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np

AUG, ORIG, OUT, PREFIX = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
OUT.mkdir(parents=True, exist_ok=True)
find = lambda d, stem: next(d.glob(f"{stem}.*"))

def tile(im, w, h, text=None):
    t = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    if text:
        cv2.putText(t, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return t

def sheet(tiles, cols, name):
    blank = np.zeros_like(tiles[0]); tiles = tiles + [blank] * (-len(tiles) % cols)
    cv2.imwrite(str(OUT / name), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])

pm = json.loads((AUG / "paste/manifest.json").read_text())["images"]
rs = random.Random(1)
pick = rs.sample(pm, min(36, len(pm)))
g, z = [], []
for m in pick:
    im = cv2.imread(str(find(AUG / "paste/images", m["image"])))
    clean = im.copy()
    for p in m["pastes"]:
        x1, y1, x2, y2 = map(int, p["box_xyxy"])
        cx, cy, half = (x1 + x2) // 2, (y1 + y2) // 2, int(0.8 * max(x2 - x1, y2 - y1))
        crop = clean[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
        if crop.size and len(z) < 48:
            z.append(tile(crop, 240, 240, p["level"]))
        cv2.rectangle(im, (x1, y1), (x2, y2), (255, 0, 255), max(2, im.shape[1] // 640))
    g.append(tile(im, 480, 270, m["group"][:24]))
for i in range(0, len(g), 12):
    sheet(g[i:i + 12], 4, f"{PREFIX}_paste_gallery_{i // 12 + 1}.jpg")
for i in range(0, len(z), 24):
    sheet(z[i:i + 24], 8, f"{PREFIX}_paste_closeups_{i // 24 + 1}.jpg")
wm = json.loads((AUG / "water/manifest.json").read_text())["images"]
w = []
for e in wm[:24]:
    w += [tile(cv2.imread(str(find(ORIG, e["source"]))), 480, 270, "original"),
          tile(cv2.imread(str(find(AUG / "water/images", e["image"]))), 480, 270, e["transform"])]
for i in range(0, len(w), 16):
    sheet(w[i:i + 16], 4, f"{PREFIX}_water_gallery_{i // 16 + 1}.jpg")
print("previews written to", OUT)
