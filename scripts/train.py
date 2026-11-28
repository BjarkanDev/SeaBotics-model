"""Train a YOLO buoy detector on the SeaBotics dataset.

Example:
    python scripts/train.py --epochs 100 --device 0
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

from paths import DATASET_YAML, PRETRAINED_WEIGHTS, RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=PRETRAINED_WEIGHTS, help="starting weights (default: %(default)s)")
    parser.add_argument("--data", type=Path, default=DATASET_YAML, help="dataset config (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="'cpu', '0', '0,1', ... (default: auto-select GPU if available)")
    parser.add_argument("--name", default="train", help="run name, results go to runs/train/<name>")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(RUNS_DIR / "train"),
        name=args.name,
    )


if __name__ == "__main__":
    main()
