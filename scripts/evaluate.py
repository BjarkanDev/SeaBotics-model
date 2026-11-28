"""Evaluate a trained model on a dataset split and print the key metrics.

Example:
    python scripts/evaluate.py --weights models/v1/YOLO26n_buoy_detector_v1.pt
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

from paths import DATASET_YAML, DEFAULT_WEIGHTS, RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="model to evaluate (default: %(default)s)")
    parser.add_argument("--data", type=Path, default=DATASET_YAML, help="dataset config (default: %(default)s)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="'cpu', '0', ... (default: auto)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(RUNS_DIR / "val"),
        name=args.weights.stem,
    )

    box = metrics.box
    print(f"\nResults for {args.weights.name} on '{args.split}' split:")
    print(f"  Precision : {box.mp:.3f}")
    print(f"  Recall    : {box.mr:.3f}")
    print(f"  mAP50     : {box.map50:.3f}")
    print(f"  mAP50-95  : {box.map:.3f}")
    print(f"Plots saved to: {metrics.save_dir}")


if __name__ == "__main__":
    main()
