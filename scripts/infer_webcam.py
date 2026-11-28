"""Run the detector live on a webcam feed. Press 'q' to quit.

Example:
    python scripts/infer_webcam.py --camera 0
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from paths import DEFAULT_WEIGHTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="model to use (default: %(default)s)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: %(default)s)")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Error: could not open camera {args.camera}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: failed to grab a frame.")
                break

            annotated = model(frame, conf=args.conf, verbose=False)[0].plot()
            cv2.imshow("Inference", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
