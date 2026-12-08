"""Augment the Zenodo KSO lobster set with the same paste and water code as kaggle/Lobster_Augmentation_Training.ipynb.

The paste cell and the water module are executed straight from the built notebook, so the method is identical to the
one used for our own frames. Zenodo-specific inputs:
  * deployment group = recording (file name before "_frame"), site = location + camera (e.g. "mpa_cam2"),
    year from the DDMMYY date in the name; frames named only "REC_nnn" form one site "REC" with unknown year;
  * no condition tags (no dark/red-lit cut-offs exist for this set);
  * no bait-bag exclusions; the near-invisible-crop filter is kept at the notebook's value;
  * clean-rim crop filter: crops whose 10% rim differs strongly from the surrounding seabed (pot mesh, rope, camera
    rig, overlay text) are skipped (rim deviation > RIM_MAX, calibrated by eye on all 380 crops, 26 Oct 2026);
  * the burned-in timestamp band (bottom-left) is a keep-out zone for crops and pastes;
  * clean-spot filter: a paste spot must look like plain seabed too (no pot, rope or tag under the lobster);
  * no cross-site fallback (match levels: recording, camera + year, camera) and a hue-gap cap of 8, because Zenodo
    recordings differ in colour balance and Poisson blending across them tinted lobsters brown (visual check).
Synthetic images are written as JPEG (quality 95) like the Zenodo originals. Water uses the veiling-light colours of
OUR train frames, so the Swedish frames take on our water colours.

    .venv/bin/python tools/augmentation/augment_zenodo.py --zenodo artifacts/external_v1/kso_homarus \
        --veil <water_veil_colours.json> --out <output folder> --scratch <temp folder>
"""
import argparse, importlib, json, random, re, shutil, sys, time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "kaggle" / "Lobster_Augmentation_Training.ipynb"
SEED = 42
N_WATER = 200
RIM_MAX = 0.12                       # max fraction of rim pixels far (> max(18, 3.5 MAD)) from the local seabed median
TIMESTAMP = (0.0, 0.92, 0.40, 1.0)   # x1, y1, x2, y2 as frame fractions
SPOT_MAX = 0.10                      # max fraction of spot pixels far from the frame's seabed median
MAX_DCHROMA = 8.0


def clean_spot(img, rect):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = g[::4, ::4]
    med = np.median(small); mad = 1.4826 * np.median(np.abs(small - med))
    x1, y1, x2, y2 = rect
    return float((np.abs(g[y1:y2, x1:x2] - med) > max(18.0, 3.5 * mad)).mean()) <= SPOT_MAX


def clean_rim(read_bgr):
    def ok(r, rect, box):
        H, W = r["height"], r["width"]
        tx1, ty1, tx2, ty2 = TIMESTAMP
        if rect[3] > ty1 * H and rect[0] < tx2 * W:
            return False
        g = cv2.cvtColor(read_bgr(r["id"]), cv2.COLOR_BGR2GRAY).astype(np.float32)
        x1, y1, x2, y2 = (v + o for v, o in zip(box, (rect[0], rect[1], rect[0], rect[1])))   # box in frame pixels
        bw, bh = x2 - x1, y2 - y1
        R = (max(0, int(x1 - bw)), max(0, int(y1 - bh)), min(W, int(x2 + bw)), min(H, int(y2 + bh)))
        reg = g[R[1]:R[3], R[0]:R[2]]
        m = np.ones(reg.shape, bool); m[int(y1) - R[1]:int(y2) - R[1], int(x1) - R[0]:int(x2) - R[0]] = False
        med = np.median(reg[m]); mad = 1.4826 * np.median(np.abs(reg[m] - med))
        cr = g[rect[1]:rect[3], rect[0]:rect[2]]
        ring = np.ones(cr.shape, bool); ring[int(y1) - rect[1]:int(y2) - rect[1], int(x1) - rect[0]:int(x2) - rect[0]] = False
        return not ring.any() or float((np.abs(cr[ring] - med) > max(18.0, 3.5 * mad)).mean()) <= RIM_MAX
    return ok


def notebook_cell(marker):
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    hits = ["".join(c["source"]) for c in cells if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, f"{marker}: {len(hits)} cells"
    return hits[0]


def zenodo_records(root):
    rows = []
    for img in sorted((root / "images").glob("*.jpg")):
        h, w = cv2.imread(str(img)).shape[:2]
        lab = (root / "labels" / f"{img.stem}.txt").read_text()
        boxes = [list(map(float, l.split()[1:5])) for l in lab.splitlines() if l.strip()]
        rec = re.sub(r"_frame.*$", "", img.stem.replace("kso__", ""))
        rows.append(dict(id=img.stem, group=rec, width=w, height=h, boxes=boxes, split="train",
                         label_status="positive" if boxes else "audit_negative", path=img))
    return rows


def zen_site(group):      # "mpa_cam2_110822_rec_020" -> "mpa_cam2"; "REC_0010" -> "REC"
    m = re.match(r"([a-z]+_cam\d+)_", group)
    return m.group(1) if m else "REC"


def zen_year(group):      # DDMMYY -> 20YY
    m = re.search(r"_cam\d+_(\d{6})_", group)
    return "20" + m.group(1)[4:] if m else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", type=Path, required=True)
    ap.add_argument("--veil", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, required=True)
    a = ap.parse_args()
    rows = zenodo_records(a.zenodo)
    rec_by_id = {r["id"]: r for r in rows}
    by_stem = {r["id"]: r["path"] for r in rows}
    print(f"zenodo: {len(rows)} images, {sum(len(r['boxes']) for r in rows)} boxes, "
          f"{sum(not r['boxes'] for r in rows)} empty, {len({r['group'] for r in rows})} recordings")

    # settings cell (PASTE_*, WATER_*) and paste cell, exactly as in the notebook
    ns = dict(Path=Path, np=np, cv2=cv2, random=random, shutil=shutil, json=json, time=time, Counter=Counter,
              lru_cache=lru_cache, os=__import__("os"))
    settings = notebook_cell("SMOKE_TEST   = os.environ.get")
    exec(settings.replace('Path(os.environ.get("LOBSTER_SCRATCH", "/tmp/lobster_scratch"))', "SCRATCH_ARG"),
         {**ns, "SCRATCH_ARG": a.scratch}, ns)
    ns.update(SCRATCH=a.scratch, RUN_ARMS=[], PASTE_EXCLUDE_CROPS=(), rec_by_id=rec_by_id, by_stem=by_stem,
              tags=lambda rid: set(), boxes_to_text=lambda boxes: "".join(
                  f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in boxes),
              C=type("C", (), {"load": staticmethod(lambda _: [])}), CANON=None, val_rows=[])
    exec(notebook_cell("def build_paste"), ns)
    ns.update(site=zen_site, year=zen_year,          # override the group-key parsers for Zenodo names
              PASTE_CROP_FILTER=clean_rim(ns["read_bgr"]), PASTE_KEEP_OUT=(TIMESTAMP,), PASTE_SPOT_FILTER=clean_spot,
              PASTE_LEVELS=("group", "site_year", "site"), PASTE_MAX_DCHROMA=MAX_DCHROMA)
    a.scratch.mkdir(parents=True, exist_ok=True)
    items, manifest, info = ns["build_paste"](rows)
    info.update(dataset="Zenodo KSO 15755673 (European lobster, W. Sweden)", group_key="recording",
                site_key="location_camera", condition_tags="none", rim_max=RIM_MAX, keep_out=[TIMESTAMP],
                spot_max=SPOT_MAX, levels=["group", "site_year", "site"], max_dchroma=MAX_DCHROMA)
    print(json.dumps({k: info[k] for k in ("synthetic_images", "synthetic_share", "crops_available", "crops_used",
                                           "pastes", "pastes_by_level", "backgrounds", "skipped")}, indent=1))

    out_p = a.out / "paste"
    shutil.rmtree(out_p, ignore_errors=True)
    (out_p / "images").mkdir(parents=True); (out_p / "labels").mkdir(parents=True)
    for path, text, name in items:
        cv2.imwrite(str(out_p / "images" / f"{name}.jpg"), cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out_p / "labels" / f"{name}.txt").write_text(text)
    (out_p / "manifest.json").write_text(json.dumps(dict(info=info, images=manifest), indent=1))

    # water: module from the notebook's %%writefile cell, veil colours from our train frames
    src = notebook_cell("class WaterAug")
    (a.scratch / "lobster_water_aug.py").write_text(src.split("\n", 1)[1])
    sys.path.insert(0, str(a.scratch))
    W = importlib.import_module("lobster_water_aug")
    st = {k: ns[k] for k in ("WATER_DEPTH", "WATER_MIN_T", "WATER_P_MONO", "WATER_P")}
    veil = np.array(json.loads(a.veil.read_text()), np.float32)
    wx = W.WaterAug(veil, p=1.0, depth=st["WATER_DEPTH"], min_mean_t=st["WATER_MIN_T"], p_mono=st["WATER_P_MONO"])
    random.seed(SEED)
    out_w = a.out / "water"
    shutil.rmtree(out_w, ignore_errors=True)
    (out_w / "images").mkdir(parents=True); (out_w / "labels").mkdir(parents=True)
    wm = []
    for r in random.Random(SEED).sample(rows, N_WATER):
        img = wx(cv2.imread(str(r["path"])))
        name = f"water__{r['id']}"
        cv2.imwrite(str(out_w / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        shutil.copy2(a.zenodo / "labels" / f"{r['id']}.txt", out_w / "labels" / f"{name}.txt")
        wm.append(dict(image=name, source=r["id"], group=r["group"], transform=wx.last))
    (out_w / "manifest.json").write_text(json.dumps(dict(settings=dict(
        p_in_training=st["WATER_P"], depth=st["WATER_DEPTH"], min_mean_t=st["WATER_MIN_T"], p_mono=st["WATER_P_MONO"],
        d_max_by_type=wx.d_max, veil="our canonical-v2 train frames", veil_colours=len(veil)), images=wm), indent=1))
    print(f"wrote {len(items)} paste + {len(wm)} water images to {a.out}")


if __name__ == "__main__":
    main()
