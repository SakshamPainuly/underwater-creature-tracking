"""Local end-to-end smoke test of Kaggle cells, plus real dataset review."""
from pathlib import Path
import json
import tempfile

import cv2
import numpy as np
from IPython.core.interactiveshell import InteractiveShell

import enhancement_lab as lab
from prepare_dataset import PATTERN, parse_labels, assign_splits


def main():
    root = Path(__file__).resolve().parents[1]
    output_parent = root / "artifacts" / "enhancement_review"
    output_parent.mkdir(parents=True, exist_ok=True)
    data = root / "AI Lobster Training Dataset/Image Data"
    set2000_labels = data / "Set 2000/batch_2_2k_labels"
    label_for = lambda image: (set2000_labels / image.name).with_suffix(".txt") if "Set 2000" in image.parts else image.with_suffix(".txt")
    source = data / "Set 2000/batch_2 (2k - imgOnly)/06_HERR_08_CW_20200903_GP120003_00001.png"
    notebook = json.loads(Path(__file__).with_name("Lobster_Green_Enhancement_Lab.ipynb").read_text())
    shell = InteractiveShell.instance()
    # Actual IPython history is exercised: portable source export must work in cells.
    for index,cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        code = code.replace("CUSTOM_IMAGE = ''", f"CUSTOM_IMAGE = {str(source)!r}")
        code = code.replace("CUSTOM_LABEL = ''", f"CUSTOM_LABEL = {str(label_for(source))!r}")
        code = code.replace("Path('/kaggle/working/enhancement_reviews')", f"Path({str(output_parent)!r})")
        result = shell.run_cell(code, store_history=True)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Notebook failed in cell {index}") from (result.error_before_exec or result.error_in_exec)
    print("NOTEBOOK_OUTPUT", shell.user_ns["REVIEW_DIR"])

    rows = []
    sources = list((data / "Set 100").glob("*.png"))
    sources += list((data / "Set 2000/batch_2 (2k - imgOnly)").glob("*.png"))
    for path in sorted(sources):
        match = PATTERN.fullmatch(path.stem)
        text = label_for(path).read_text() if label_for(path).exists() else ""
        boxes = parse_labels(text, path.name)
        rows.append(dict(image_id=path.stem, source=str(path), deployment=match[1],
                         label_text=text, boxes=boxes, background=not bool(boxes)))
    assert len(rows) == 2105
    assert sum(not r["background"] for r in rows) == 1864
    assign_splits(rows)
    chosen = lab.select_review_rows(rows, 6, source.stem)
    set100 = next(r for r in rows if "scene" in r["image_id"] and r["split"] != "test")
    if set100 not in chosen:
        chosen.append(set100)
    target = Path(tempfile.mkdtemp(prefix="dataset-review-", dir=output_parent))
    diagnostics = []
    for row in chosen:
        original = Path(row["source"]).read_bytes()
        raw = cv2.imread(row["source"])
        fig, scores = lab.compare_image(row, lab.enhancement_profiles(), target)
        lab.plt.close(fig)
        for name in lab.enhancement_profiles():
            image = cv2.imread(str(target / row["image_id"] / f"{name}.png"))
            assert image.shape == raw.shape
        assert Path(row["source"]).read_bytes() == original
        diagnostics.extend(scores)
    lab.pd.DataFrame(diagnostics).to_csv(target / "diagnostics.csv", index=False)
    (target / "verification.json").write_text(json.dumps({
        "images": len(chosen), "profiles_per_image": 5,
        "source_images_unchanged": True, "geometry_preserved": True,
        "includes_set100": True, "includes_negative": any(r["background"] for r in chosen),
        "splits": sorted({r["split"] for r in chosen}),
        "notebook_smoke_test": "all code cells executed in actual IPython; custom image; export disabled",
        "no_detection_accuracy_claim": True}, indent=2))
    print("DATASET_REVIEW", target)


if __name__ == "__main__":
    main()
