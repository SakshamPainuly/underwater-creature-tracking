"""Create bounding-box previews for the next 20 YOLO-labelled images."""

from pathlib import Path

import cv2

from visualize_bounding_box import IMAGE_EXTENSIONS, draw_yolo_boxes


DATASET_FOLDER = Path("AI Lobster Training Dataset/Set 100")
OUTPUT_FOLDER = Path("bounding_box_previews_20")
CONTACT_SHEET = Path("bounding_box_contact_sheet_20.jpg")
NUMBER_OF_IMAGES = 20
SKIP_FIRST_PAIR = 1  # The first pair was shown by visualize_bounding_box.py.


def find_pairs(folder: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for image_path in sorted(
        path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    ):
        label_path = image_path.with_suffix(".txt")
        if label_path.is_file():
            pairs.append((image_path, label_path))
    return pairs


def make_contact_sheet(images: list[Path], output_path: Path) -> None:
    thumbnails = []
    thumbnail_width, thumbnail_height = 480, 272

    for number, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read generated preview: {image_path}")

        thumbnail = cv2.resize(image, (thumbnail_width, thumbnail_height))
        cv2.rectangle(thumbnail, (0, 0), (145, 34), (0, 0, 0), thickness=-1)
        cv2.putText(
            thumbnail,
            f"Image {number}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        thumbnails.append(thumbnail)

    rows = []
    columns = 4
    for index in range(0, len(thumbnails), columns):
        row = thumbnails[index : index + columns]
        while len(row) < columns:
            blank = row[0].copy()
            blank[:] = 255
            row.append(blank)
        rows.append(cv2.hconcat(row))

    contact_sheet = cv2.vconcat(rows)
    if not cv2.imwrite(str(output_path), contact_sheet):
        raise OSError(f"Could not save contact sheet: {output_path}")


def main() -> None:
    all_pairs = find_pairs(DATASET_FOLDER)
    selected_pairs = all_pairs[
        SKIP_FIRST_PAIR : SKIP_FIRST_PAIR + NUMBER_OF_IMAGES
    ]
    if len(selected_pairs) < NUMBER_OF_IMAGES:
        raise ValueError(
            f"Only found {len(selected_pairs)} pairs after skipping the first pair."
        )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    generated_images = []
    for image_path, label_path in selected_pairs:
        output_path = OUTPUT_FOLDER / f"{image_path.stem}_boxed.jpg"
        box_count = draw_yolo_boxes(image_path, label_path, output_path)
        generated_images.append(output_path)
        print(f"{image_path.name}: {box_count} box(es) -> {output_path}")

    make_contact_sheet(generated_images, CONTACT_SHEET)
    print(f"Contact sheet saved to: {CONTACT_SHEET.resolve()}")


if __name__ == "__main__":
    main()
