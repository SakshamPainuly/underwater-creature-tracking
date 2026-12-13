"""Draw YOLO boxes on the first five matched image/label pairs in Set 2000."""

from pathlib import Path

from visualize_20_bounding_boxes import make_contact_sheet
from visualize_bounding_box import IMAGE_EXTENSIONS, draw_yolo_boxes


IMAGE_FOLDER = Path("AI Lobster Training Dataset/Set 2000/batch_2 (2k - imgOnly)")
LABEL_FOLDER = Path("AI Lobster Training Dataset/Set 2000/batch_2_2k_labels")
OUTPUT_FOLDER = Path("set_2000_bounding_box_previews_5")
CONTACT_SHEET = Path("set_2000_bounding_box_contact_sheet_5.jpg")


def find_first_five_pairs() -> list[tuple[Path, Path]]:
    pairs = []
    for image_path in sorted(
        path for path in IMAGE_FOLDER.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    ):
        label_path = LABEL_FOLDER / f"{image_path.stem}.txt"
        if label_path.is_file():
            pairs.append((image_path, label_path))
        if len(pairs) == 5:
            return pairs

    raise ValueError(f"Only found {len(pairs)} matched image/label pairs.")


def main() -> None:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    generated_images = []

    for image_path, label_path in find_first_five_pairs():
        output_path = OUTPUT_FOLDER / f"{image_path.stem}_boxed.jpg"
        box_count = draw_yolo_boxes(image_path, label_path, output_path)
        generated_images.append(output_path)
        print(f"{image_path.name}: {box_count} box(es) -> {output_path}")

    make_contact_sheet(generated_images, CONTACT_SHEET)
    print(f"Contact sheet saved to: {CONTACT_SHEET.resolve()}")


if __name__ == "__main__":
    main()
