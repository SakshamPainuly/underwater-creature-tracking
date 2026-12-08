"""Annotation audit: build the review set and record decisions without touching labels.

Review set (v1):
* every assumed negative (Set 2000 frames with no label file) - 241 frames
* two labelled frames per deployment group (45 groups), one preferring hard
  conditions (dark / low contrast / red-lit / crowded), chosen by a fixed hash

Images are re-encoded as 1440-px-wide JPEGs inside base64 JSON bundles for the
review page only. Training never uses these files. Raw images/labels are read-only.

Decisions recorded on the review page are exported with `decisions`, which writes
artifacts/annotation_audit_v1/decisions.json: a separate correction layer.
Original label files are never edited; a later step can build a corrected label
set in a new folder from this layer.

    python -m underwater_lobster.annotation_audit build
"""
from __future__ import annotations

import base64
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .canonical import IMAGE_DATA, OUT as CANON, load
from .conditions import load_conditions

AUDIT = CANON.parent / "annotation_audit_v1"
BUNDLE_SIZE = 24
WIDTH = 1440
QUALITY = 80
HARD = ("red_lit", "dark", "low_contrast", "crowded")


def _h(s: str) -> str:
    return hashlib.sha1(f"audit-v1:{s}".encode()).hexdigest()


def select(records, cond) -> list[dict]:
    neg = [r for r in records if r["label_status"] == "assumed_negative"]
    by_group = defaultdict(list)
    for r in records:
        if r["boxes"]:
            by_group[r["group"]].append(r)
    pos = []
    for g in sorted(by_group):
        rows = sorted(by_group[g], key=lambda r: _h(r["id"]))
        hard = [r for r in rows if set(cond[r["id"]]["tags"]) & set(HARD)]
        first = hard[0] if hard else rows[0]
        pos.append(first)
        rest = [r for r in rows if r is not first]
        if rest:
            pos.append(rest[0])
    neg.sort(key=lambda r: (r["split"] != "train", r["split"], r["group"], r["id"]))
    pos.sort(key=lambda r: (r["split"] != "train", r["split"], r["group"], r["id"]))
    return [dict(r, kind="negative") for r in neg] + [dict(r, kind="positive") for r in pos]


def build(out: Path = AUDIT) -> dict:
    import cv2
    records = load()
    cond = load_conditions()["images"]
    items = select(records, cond)
    (out / "bundles").mkdir(parents=True, exist_ok=True)
    manifest = []
    for b in range(0, len(items), BUNDLE_SIZE):
        chunk = items[b:b + BUNDLE_SIZE]
        payload = {}
        for r in chunk:
            im = cv2.imread(str(IMAGE_DATA / r["image"]))
            h = round(im.shape[0] * WIDTH / im.shape[1])
            small = cv2.resize(im, (WIDTH, h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            if not ok:
                raise ValueError(r["id"])
            payload[r["id"]] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
            c = cond[r["id"]]
            manifest.append(dict(id=r["id"], kind=r["kind"], split=r["split"], group=r["group"],
                                 bundle=b // BUNDLE_SIZE, w=r["width"], h=r["height"],
                                 boxes=[[round(v, 6) for v in x] for x in r["boxes"]],
                                 tags=c["tags"], lum=round(c["luminance"], 1)))
        (out / "bundles" / f"b{b // BUNDLE_SIZE:02d}.json").write_text(json.dumps(payload))
        print(f"bundle {b // BUNDLE_SIZE}: {len(chunk)} images", flush=True)
    (out / "review_manifest.json").write_text(json.dumps(manifest))
    summary = dict(version="annotation-audit-v1", items=len(manifest),
                   negatives=sum(m["kind"] == "negative" for m in manifest),
                   positives=sum(m["kind"] == "positive" for m in manifest),
                   bundles=len({m["bundle"] for m in manifest}), jpeg_width=WIDTH, jpeg_quality=QUALITY,
                   note="Review copies only; never used for training. Raw files unchanged.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def decisions(rows: list[dict], out: Path = AUDIT) -> Path:
    """Write the correction layer from exported review rows (id, verdict, points, note)."""
    manifest = {m["id"]: m for m in json.loads((out / "review_manifest.json").read_text())}
    clean = []
    for r in rows:
        if r["id"] not in manifest:
            raise ValueError(f"Unknown image id {r['id']}")
        clean.append(dict(id=r["id"], kind=manifest[r["id"]]["kind"], split=manifest[r["id"]]["split"],
                          verdict=r["verdict"], points=r.get("points", []), note=r.get("note", "")))
    path = out / "decisions.json"
    path.write_text(json.dumps(dict(version="annotation-audit-v1", decisions=clean,
                                    reviewed=len(clean), of=len(manifest)), indent=1))
    return path


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["build"]:
        print(json.dumps(build(), indent=2))
    else:
        raise SystemExit(__doc__)
