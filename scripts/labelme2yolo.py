"""Convert Labelme JSON annotations to YOLO txt labels.

Class names and ids are read from dataset/dataset.yaml, so the mapping is
defined in one place only. Only rectangle shapes are converted.

Example:
    python scripts/labelme2yolo.py --split train
    python scripts/labelme2yolo.py --input path/to/jsons --output path/to/labels
"""

import argparse
import json
from pathlib import Path

import yaml

from paths import DATASET_DIR, DATASET_YAML


def load_class_mapping(dataset_yaml: Path) -> dict[str, int]:
    """Return {class_name: class_id} from an Ultralytics dataset config."""
    with dataset_yaml.open(encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    return {name: int(idx) for idx, name in names.items()}


def shape_to_yolo(shape: dict, img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Convert a Labelme rectangle to normalised (x_center, y_center, width, height)."""
    (x1, y1), (x2, y2) = shape["points"][:2]
    xmin, xmax = sorted((x1, x2))  # rectangles may be drawn in any direction
    ymin, ymax = sorted((y1, y2))
    return (
        (xmin + xmax) / 2 / img_w,
        (ymin + ymax) / 2 / img_h,
        (xmax - xmin) / img_w,
        (ymax - ymin) / img_h,
    )


def convert_file(json_path: Path, output_dir: Path, class_mapping: dict[str, int]) -> int:
    """Convert one Labelme file. Returns the number of boxes written."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    img_w, img_h = data["imageWidth"], data["imageHeight"]

    lines = []
    for shape in data.get("shapes", []):
        label = shape.get("label")
        if label not in class_mapping:
            print(f"Warning: {json_path.name}: unknown label '{label}', skipping.")
            continue
        if shape.get("shape_type") != "rectangle":
            print(f"Warning: {json_path.name}: non-rectangle shape '{shape.get('shape_type')}', skipping.")
            continue
        x, y, w, h = shape_to_yolo(shape, img_w, img_h)
        lines.append(f"{class_mapping[label]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

    (output_dir / f"{json_path.stem}.txt").write_text("".join(lines), encoding="utf-8")
    return len(lines)


def convert_dir(input_dir: Path, output_dir: Path, class_mapping: dict[str, int]) -> None:
    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        print(f"No .json files found in {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    boxes = sum(convert_file(p, output_dir, class_mapping) for p in json_files)
    print(f"Converted {len(json_files)} files ({boxes} boxes) -> {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--split", choices=["train", "val", "test"],
        help="shortcut for --input dataset/images/<split> --output dataset/labels/<split>",
    )
    parser.add_argument("--input", type=Path, help="directory containing Labelme .json files")
    parser.add_argument("--output", type=Path, help="directory to write YOLO .txt files to")
    parser.add_argument("--data", type=Path, default=DATASET_YAML, help="dataset config with class names")
    args = parser.parse_args()

    if args.split:
        args.input = args.input or DATASET_DIR / "images" / args.split
        args.output = args.output or DATASET_DIR / "labels" / args.split
    if not (args.input and args.output):
        parser.error("give either --split, or both --input and --output")
    return args


def main() -> None:
    args = parse_args()
    convert_dir(args.input, args.output, load_class_mapping(args.data))


if __name__ == "__main__":
    main()
