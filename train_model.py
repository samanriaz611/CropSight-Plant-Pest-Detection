"""Train a YOLO detector using the cleaned dataset created by Untitled-2.py."""

import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

from ultralytics import YOLO
import yaml


DATA_YAML = next(
    (
        path
        for path in (
            ROOT / "preprocessing" / "cleaned_dataset" / "data.yaml",
            ROOT / "processed_dataset" / "data.yaml",
        )
        if path.is_file()
    ),
    None,
)

if DATA_YAML is None:
    raise SystemExit(
        "Dataset configuration was not found. Run "
        "`python .\\preprocessing\\prepare_dataset.py` first."
    )

dataset_root = DATA_YAML.parent
dataset_config = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
class_names = dataset_config["names"]
if isinstance(class_names, dict):
    class_names = [class_names[index] for index in sorted(class_names, key=int)]

image_dir = dataset_root / "train" / "images"
label_dir = dataset_root / "train" / "labels"
image_by_stem = {path.stem: path for path in image_dir.iterdir() if path.is_file()}
images_by_class: dict[int, list[Path]] = {
    class_id: [] for class_id in range(len(class_names))
}
for label_path in label_dir.glob("*.txt"):
    image_path = image_by_stem.get(label_path.stem)
    if image_path is None:
        continue
    classes_in_image = {
        int(row.split()[0])
        for row in label_path.read_text(encoding="utf-8").splitlines()
        if row.strip()
    }
    for class_id in classes_in_image:
        if class_id in images_by_class:
            images_by_class[class_id].append(image_path)

randomizer = random.Random(42)
selected_images: set[Path] = set()
images_per_class = 12
for class_id, class_images in images_by_class.items():
    randomizer.shuffle(class_images)
    selected_images.update(class_images[:images_per_class])

missing_classes = [
    str(class_names[class_id])
    for class_id, class_images in images_by_class.items()
    if not class_images
]
if missing_classes:
    raise SystemExit(f"No labeled training images found for classes: {', '.join(missing_classes)}")

if not selected_images:
    raise SystemExit(f"No labeled training images found in: {label_dir}")

image_list = dataset_root / "balanced_train.txt"
image_list.write_text(
    "\n".join(str(path.resolve()) for path in sorted(selected_images)) + "\n",
    encoding="utf-8",
)

balanced_config = {
    **dataset_config,
    "path": str(dataset_root.resolve()),
    "train": str(image_list.resolve()),
}
balanced_yaml = dataset_root / "balanced_data.yaml"
balanced_yaml.write_text(
    yaml.safe_dump(balanced_config, sort_keys=False),
    encoding="utf-8",
)

# A balanced, bounded CPU run keeps every trained class in the sample.
model = YOLO("yolo11n.pt")
model.train(
    data=str(balanced_yaml),
    epochs=5,
    imgsz=320,
    batch=1,
    project=str(ROOT / "runs" / "detect"),
    name="crop_pest_balanced",
    patience=5,
    workers=0,
    cache=False,
)

best_weights = ROOT / "runs" / "detect" / "crop_pest_balanced" / "weights" / "best.pt"
print(f"Training complete. Best model weights: {best_weights}")
