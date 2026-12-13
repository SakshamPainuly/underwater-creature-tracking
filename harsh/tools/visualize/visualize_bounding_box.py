"""Draw YOLO bounding boxes from the first image/label pair in a folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def find_first_pair(folder: Path) -> tuple[Path, Path]:
    """Return the alphabetically first image that has a matching .txt label."""
    for image_path in sorted(
        path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    ):
        label_path = image_path.with_suffix(".txt")
        if label_path.is_file():
            return image_path, label_path

    raise FileNotFoundError(f"No matching image and .txt label found in: {folder}")


def draw_yolo_boxes(image_path: Path, label_path: Path, output_path: Path) -> int:
    """Draw normalized YOLO labels and return the number of boxes drawn."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image_height, image_width = image.shape[:2]
    box_count = 0

    with label_path.open(encoding="utf-8") as labels:
        for line_number, line in enumerate(labels, start=1):
            if not line.strip():
                continue

            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"Invalid YOLO label at {label_path}:{line_number}: {line.strip()}"
                )

            class_id, x_center, y_center, box_width, box_height = fields
            x_center = float(x_center) * image_width
            y_center = float(y_center) * image_height
            box_width = float(box_width) * image_width
            box_height = float(box_height) * image_height

            x1 = max(0, round(x_center - box_width / 2))
            y1 = max(0, round(y_center - box_height / 2))
            x2 = min(image_width - 1, round(x_center + box_width / 2))
            y2 = min(image_height - 1, round(y_center + box_height / 2))

            color = (0, 255, 0)  # OpenCV uses BGR: bright green.
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=4)
            cv2.putText(
                image,
                f"class {class_id}",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                thickness=2,
                lineType=cv2.LINE_AA,
            )
            box_count += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not save output image: {output_path}")
    return box_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show bounding boxes from the first matching image and YOLO label."
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path("AI Lobster Training Dataset/Set 100"),
        help="Folder containing matching image and .txt files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bounding_box_preview.png"),
        help="Path for the image with bounding boxes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path, label_path = find_first_pair(args.folder)
    count = draw_yolo_boxes(image_path, label_path, args.output)
    print(f"Image: {image_path}")
    print(f"Labels: {label_path}")
    print(f"Drew {count} bounding box(es)")
    print(f"Saved preview: {args.output.resolve()}")


if __name__ == "__main__":
    main()
