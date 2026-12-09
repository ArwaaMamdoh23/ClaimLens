"""Prepare CarDD COCO annotations and image splits for Ultralytics YOLO."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "data" / "CarDD_release" / "CarDD_COCO"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "CarDD_YOLO"
SPLITS = {
    "train2017": "train",
    "val2017": "val",
    "test2017": "test",
}


def _normalized_box(bbox: list[float], image_width: int, image_height: int) -> tuple[float, ...] | None:
    x, y, width, height = bbox
    if image_width <= 0 or image_height <= 0 or width <= 0 or height <= 0:
        return None
    center_x = (x + width / 2) / image_width
    center_y = (y + height / 2) / image_height
    return (
        min(max(center_x, 0.0), 1.0),
        min(max(center_y, 0.0), 1.0),
        min(max(width / image_width, 0.0), 1.0),
        min(max(height / image_height, 0.0), 1.0),
    )


def _write_split(source_split: str, yolo_split: str, class_ids: dict[int, int]) -> tuple[int, int]:
    annotation_path = SOURCE_ROOT / "annotations" / f"instances_{source_split}.json"
    source_images = SOURCE_ROOT / source_split
    images = json.loads(annotation_path.read_text(encoding="utf-8"))
    image_by_id = {image["id"]: image for image in images["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in images["annotations"]:
        annotations_by_image[annotation["image_id"]].append(annotation)

    image_output = OUTPUT_ROOT / "images" / yolo_split
    label_output = OUTPUT_ROOT / "labels" / yolo_split
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    class_counts: Counter[str] = Counter()

    for image in images["images"]:
        file_name = Path(image["file_name"]).name
        source_path = source_images / file_name
        target_image = image_output / file_name
        if not source_path.is_file():
            raise FileNotFoundError(f"Dataset image missing: {source_path}")
        if not target_image.exists():
            # Hard links keep one copy of the large image files on disk.
            os.link(source_path, target_image)

        label_lines = []
        for annotation in annotations_by_image.get(image["id"], []):
            box = _normalized_box(annotation["bbox"], image["width"], image["height"])
            if box is None:
                continue
            class_id = class_ids[annotation["category_id"]]
            class_counts[str(class_id)] += 1
            label_lines.append(f"{class_id} " + " ".join(f"{value:.6f}" for value in box))

        label_path = label_output / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    return len(images["images"]), sum(class_counts.values())


def prepare_dataset() -> None:
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_ROOT}. Remove it manually only if you want to rebuild."
        )

    train_json = json.loads(
        (SOURCE_ROOT / "annotations" / "instances_train2017.json").read_text(encoding="utf-8")
    )
    categories = sorted(train_json["categories"], key=lambda category: category["id"])
    category_ids = {category["id"]: index for index, category in enumerate(categories)}

    split_counts = {}
    for source_split, yolo_split in SPLITS.items():
        split_counts[yolo_split] = _write_split(source_split, yolo_split, category_ids)

    class_names = "\n".join(
        f"  {index}: \"{category['name']}\"" for index, category in enumerate(categories)
    )
    dataset_path = OUTPUT_ROOT.resolve().as_posix()
    yaml_content = (
        f"path: '{dataset_path}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names:\n{class_names}\n"
    )
    (OUTPUT_ROOT / "dataset.yaml").write_text(yaml_content, encoding="utf-8")

    for split, (image_count, annotation_count) in split_counts.items():
        print(f"{split}: {image_count} images, {annotation_count} damage boxes")
    print(f"Classes: {[category['name'] for category in categories]}")
    print(f"YOLO dataset config: {OUTPUT_ROOT / 'dataset.yaml'}")


if __name__ == "__main__":
    prepare_dataset()
