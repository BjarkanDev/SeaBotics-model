"""Run the detector on a video file and save an annotated copy.

Example:
    python scripts/infer_video.py --source videos/input/20261004_094612.mp4 --show
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from paths import DEFAULT_VIDEO, DEFAULT_WEIGHTS, OUTPUT_VIDEOS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="model to use (default: %(default)s)")
    parser.add_argument("--source", type=Path, default=DEFAULT_VIDEO, help="input video (default: %(default)s)")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="output video (default: videos/output/<weights>_<source>.mp4)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    parser.add_argument("--show", action="store_true", help="show a live preview while processing (press 'q' to stop)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or OUTPUT_VIDEOS_DIR / f"{args.weights.stem}_{args.source.stem}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Error: could not open video file '{args.source}'")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            annotated = model(frame, conf=args.conf, verbose=False)[0].plot()
            writer.write(annotated)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{total} frames")

            if args.show:
                cv2.imshow("Inference", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Saved {frame_idx} frames to {output}")


if __name__ == "__main__":
    main()
