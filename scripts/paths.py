"""Shared repository paths and defaults.

All paths are resolved relative to the repository root, so the scripts work
no matter which directory they are launched from.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset"
DATASET_YAML = DATASET_DIR / "dataset.yaml"

MODELS_DIR = ROOT / "models"
PRETRAINED_WEIGHTS = MODELS_DIR / "pretrained" / "yolo26n.pt"
# Bump this when a new model version becomes the default.
DEFAULT_WEIGHTS = MODELS_DIR / "v2" / "YOLO26n_buoy_detector_v2.pt"

VIDEOS_DIR = ROOT / "videos"
INPUT_VIDEOS_DIR = VIDEOS_DIR / "input"
OUTPUT_VIDEOS_DIR = VIDEOS_DIR / "output"
DEFAULT_VIDEO = INPUT_VIDEOS_DIR / "20261004_094612.mp4"

# Ultralytics output (training runs, validation plots). Ignored by git.
RUNS_DIR = ROOT / "runs"
