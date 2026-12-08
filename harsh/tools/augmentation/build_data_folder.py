"""Assemble "Original + Augmented Data/" at the project root (26 Oct 2026, at Harsh's request).

Originals are APFS clones (`cp -c`): independent files that share disk blocks, so the raw data in
`AI Lobster Training Dataset/` is never moved or edited and the copies cost almost no disk space.
Augmented sets are moved in from where they were built.

    .venv/bin/python tools/augmentation/build_data_folder.py --zenodo-aug <dir with paste/ water/> \
        --zenodo-previews <dir>
"""
import argparse, csv, json, shutil, subprocess, zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "AI Lobster Training Dataset" / "Image Data"
KIT = ROOT / "artifacts" / "lobster_kit.zip"
ZEN = ROOT / "artifacts" / "external_v1" / "kso_homarus"
OURS_AUG = ROOT / "artifacts" / "augmentation_v1"
OUT = ROOT / "Original + Augmented Data"
O, A, P = OUT / "1 Original", OUT / "2 Augmented", OUT / "3 Previews"
SPLIT_DIR = {"train": "train", "val": "val", "test": "test (locked - never tune on it)"}


def clone(srcs, dst):
    dst.mkdir(parents=True, exist_ok=True)
    srcs = [str(s) for s in srcs]
    for i in range(0, len(srcs), 200):
        subprocess.run(["cp", "-c", *srcs[i:i + 200], str(dst)], check=True)


def sources_csv(aug_dir, path, ext):
    rows = []
    for m in json.loads((aug_dir / "paste" / "manifest.json").read_text())["images"]:
        rows.append(dict(augmented_image=m["image"] + ext, type="paste", source_image=m["background"] + ext,
                         source_role="background (" + ("empty frame" if m["background_status"] == "audit_negative"
                                                       else "labelled frame") + ")",
                         deployment=m["group"], lobsters_pasted=len(m["pastes"]),
                         lobsters_taken_from="; ".join(f'{p["crop"]}{ext} (box {p["box_index"]}, {p["level"]})'
                                                       for p in m["pastes"]), transform=""))
    for e in json.loads((aug_dir / "water" / "manifest.json").read_text())["images"]:
        rows.append(dict(augmented_image=e["image"] + ext, type="water", source_image=e["source"] + ext,
                         source_role="whole frame recoloured", deployment=e["group"], lobsters_pasted="",
                         lobsters_taken_from="", transform=e["transform"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-aug", type=Path, required=True)
    ap.add_argument("--zenodo-previews", type=Path, required=True)
    a = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; remove it first to rebuild")
    z = zipfile.ZipFile(KIT)
    recs = json.loads(z.read("lobster_kit/canonical_v2/images.json"))
    excluded = json.loads(z.read("lobster_kit/canonical_v2/excluded.json"))

    ours = O / "Our lobsters - canonical-v2"
    for split, d in SPLIT_DIR.items():
        rows = [r for r in recs if r["split"] == split]
        clone([RAW / r["image"] for r in rows], ours / d / "images")
        (ours / d / "labels").mkdir(parents=True)
        for r in rows:
            (ours / d / "labels" / f"{r['id']}.txt").write_bytes(z.read(f"lobster_kit/canonical_v2/labels/{r['id']}.txt"))
    exd = ours / "excluded - needs relabelling"
    clone([RAW / r["image"] for r in excluded], exd / "images")
    with open(exd / "excluded.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "split", "reason", "audit_note"])
        for r in excluded:
            w.writerow([Path(r["image"]).name, r["split"], r["exclusion"], (r.get("audit") or {}).get("note", "")])
    clone(sorted((RAW / "zExtra Photos").glob("*.png")), O / "zExtra - no labels" / "images")
    zo = O / "Zenodo KSO - European lobster"
    clone(sorted((ZEN / "images").glob("*.jpg")), zo / "images")
    clone(sorted((ZEN / "labels").glob("*.txt")), zo / "labels")
    (zo / "CITATION.txt").write_text(
        "Zenodo record 15755673 (RFDETR_model X.zip), European lobster, baited cameras above pots, W. Sweden.\n"
        "Licence CC BY 4.0. Cite: Fiorina, Obst, Sundelof, Ljungberg, Sande (2025).\n"
        "Packaged by tools/external_data/package_kso_zenodo.py (polygons -> boxes, splits merged, files prefixed kso__).\n")

    our_aug = A / "Our lobsters"; our_aug.mkdir(parents=True)
    for d in ("paste", "water"):
        shutil.move(str(OURS_AUG / d), str(our_aug / d))
    shutil.move(str(OURS_AUG / "augmented_image_sources.csv"), str(our_aug / "augmented_image_sources.csv"))
    shutil.move(str(OURS_AUG / "README.md"), str(our_aug / "README.md"))
    P.mkdir(parents=True)
    for f in sorted((OURS_AUG / "previews").glob("*.jpg")):
        shutil.move(str(f), str(P / f"our_{f.name}"))
    zen_aug = A / "Zenodo KSO"; zen_aug.mkdir(parents=True)
    for d in ("paste", "water"):
        shutil.move(str(a.zenodo_aug / d), str(zen_aug / d))
    sources_csv(zen_aug, zen_aug / "augmented_image_sources.csv", ".jpg")
    for f in sorted(a.zenodo_previews.glob("*.jpg")):
        shutil.copy2(f, P / f.name)
    (OURS_AUG / "previews").rmdir()
    (OURS_AUG / "MOVED.md").write_text("Moved on 26 Oct 2026 to `Original + Augmented Data/2 Augmented/Our lobsters/` "
                                       "(previews in `3 Previews/`).\n")

    counts = []
    for d in sorted(p for p in OUT.rglob("images") if p.is_dir()):
        n = sum(1 for f in d.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        nl = sum(1 for f in (d.parent / "labels").glob("*.txt")) if (d.parent / "labels").exists() else 0
        counts.append((str(d.parent.relative_to(OUT)), n, nl))
    with open(OUT / "counts.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["folder", "images", "label_files"]); w.writerows(counts)
    for c in counts:
        print(f"{c[0]:70s} {c[1]:5d} images {c[2]:5d} labels")


if __name__ == "__main__":
    main()
