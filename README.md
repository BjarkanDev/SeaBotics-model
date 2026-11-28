# SeaBotics buoy detector

Training and testing of a YOLO26n model that detects **red**, **yellow** and **green** buoys,
for the SeaBotics boat's OAK camera.

## Repository layout

```
seabotics-model-test/
├── config/
│   └── oak_camera.yaml          # depthai-ros driver parameters (runs the model on the OAK camera)
├── dataset/
│   ├── dataset.yaml             # Ultralytics dataset config (classes + splits)
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/ # YOLO txt labels
├── models/
│   ├── pretrained/yolo26n.pt    # base weights used for training
│   ├── v1/                      # model v1 weights + test-set results
│   └── v2/                      # model v2 weights, training run and test-set results (current default)
├── scripts/
│   ├── train.py                 # train a new model
│   ├── evaluate.py              # metrics on the test split
│   ├── infer_video.py           # annotate a video file
│   ├── infer_webcam.py          # live inference on a webcam
│   ├── labelme2yolo.py          # convert Labelme annotations to YOLO labels
│   └── paths.py                 # shared paths and default model
├── videos/
│   ├── input/                   # raw test footage
│   └── output/                  # annotated videos
└── runs/                        # Ultralytics output (git-ignored)
```

Large binaries (`*.jpg`, `*.mp4`, `*.avi`) are stored with Git LFS, so run `git lfs install` before cloning.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Usage

All scripts can be run from any directory and take `--help` for every option.
By default they use the current model, `models/v2/YOLO26n_buoy_detector_v2.pt`
(change `DEFAULT_WEIGHTS` in `scripts/paths.py` to update this).

```bash
# Train (GPU is picked automatically if available; use --device cpu to force CPU)
python scripts/train.py --epochs 100

# Evaluate on the test split
python scripts/evaluate.py
python scripts/evaluate.py --weights models/v1/YOLO26n_buoy_detector_v1.pt

# Annotate a video (writes to videos/output/)
python scripts/infer_video.py --source videos/input/20261004_094612.mp4 --show

# Live webcam
python scripts/infer_webcam.py --camera 0
```

Training results go to `runs/train/<name>/`. To publish a new model version, copy
`runs/train/<name>/weights/best.pt` to `models/vN/YOLO26n_buoy_detector_vN.pt`, together
with the run's plots, and update `DEFAULT_WEIGHTS`.

### Adding training data

1. Put new images in `dataset/images/<split>/` and annotate them with rectangles in Labelme
   (`labelme dataset/images/train`), using the labels `red_buoy`, `yellow_buoy` and `green_buoy`.
2. Convert the annotations: `python scripts/labelme2yolo.py --split train`

Class names and ids are defined only in `dataset/dataset.yaml`.

## Models

| Version | Weights | Notes |
|---|---|---|
| v1 | `models/v1/YOLO26n_buoy_detector_v1.pt` | First version |
| v2 | `models/v2/YOLO26n_buoy_detector_v2.pt` | Current default. 100 epochs, 640 px. Best validation epoch: P 0.985, R 0.968, mAP50 0.995, mAP50-95 0.695 |

Test-set plots for each version are in `models/vN/test_results/`; the full v2 training run
(loss curves, `results.csv`, `args.yaml`, last checkpoint) is in `models/v2/training/`.

## Running on the OAK camera (ROS 2)

`config/oak_camera.yaml` configures the depthai-ros driver to run the detector on the camera.
It expects the model exported for the OAK (RVC2) as `YOLO26n_buoy_detector.rvc2.tar.xz`.

```bash
# Start the camera driver
ros2 launch depthai_ros_driver_v3 driver.launch.py \
  params_file:=/absolute/path/to/config/oak_camera.yaml

# Draw the detections on the image stream
ros2 component load /oak_container depthai_filters_v3 depthai_filters::Detection2DOverlay
```
