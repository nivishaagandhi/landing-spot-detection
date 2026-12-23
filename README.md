# Autonomous Drone Landing with RGB and Point Cloud Data

A modular pipeline for preparing, training and evaluating **aerial image segmentation models** (**YOLOv8** and **BiSeNetV2**) that recognise surface types in UAV imagery. It supports landing spot detection: finding places where a drone can land safely.

**This repository contains the RGB part**, which was my focus in the project. The point cloud part is described below for context, but its code is not included.

| | |
|---|---|
| **Author** | Nivisha Gandhi, freelance AI Engineer |
| **Project** | Technical University of Munich (TUM), with an industry partner |
| **Period** | August 2025 – January 2026 |
| **Testing** | In simulation, with real data captured by drone |

**Contents:** [The task](#the-task) · [What I did](#what-i-did) · [Repository layout](#repository-layout) · [Installation](#installation) · [Workflow](#workflow) · [Classes](#classes) · [Limitations](#limitations-and-next-steps) · [Credits](#data-and-credits)

---

## The task

A drone that lands on its own has to judge the ground below it while it is moving. A good landing spot has to meet several criteria at once:

| Criterion | What it checks | Main source |
|---|---|---|
| **Surface type** | Is it something a drone can land on? | RGB |
| **Slope** | Is the ground close enough to horizontal? | Point cloud |
| **Outliers and roughness** | Is the surface even, with nothing sticking out? | Point cloud |
| **Size and free airspace** | Is the spot big enough, with no obstacles above it? | Point cloud |
| **Measurement uncertainty** | How far can the measurements be trusted? | Point cloud |
| **Distance** | How far away is the spot? Used only to rank the options. | Position |

The two sensors complement each other. Grass and shallow water can both look flat in a point cloud, while a slope can be hard to see in a single image.

```mermaid
flowchart LR
    A[RGB images] --> C[Surface type]
    B[Point cloud] --> D[Slope, outliers and roughness]
    B --> E[Size and free airspace]
    C --> F{Acceptable?}
    D --> F
    E --> F
    F -- No --> G[Reject]
    F -- Yes --> H[Score and rank spots]
    I[Distance to drone] --> H
```

*Simplified view of the task. This repository covers the step from RGB images to surface type.*

## What I did

I worked mostly on RGB segmentation. I tried out different models, including BiSeNet and YOLO, and eventually moved to SAM 3. This repository holds the YOLOv8 and BiSeNetV2 work. The SAM 3 work is not part of it.

---

## Repository layout

```
├── setup_scripts/       Stage 1: dataset preparation (01–07)
├── yolo/                Stage 2: YOLOv8 segmentation (06–10)
├── bisenet_pipeline/    Stage 3: BiSeNetV2 segmentation (11–13)
├── configs/             Classes, color map and training settings
├── pretrained/          Cityscapes weights for BiSeNetV2
├── BiSeNet/             Git submodule with the model code
└── data/                Dataset (not in Git)
    └── aerial_dataset/
        ├── train/ val/ test/
        │   ├── images/          Links to the RGB images
        │   ├── color_labels/    Links to the color masks
        │   └── labels/          YOLO labels (.txt) and label ID masks (.png)
        ├── bisenet_dataset/     Links and remapped masks for BiSeNetV2
        └── data.yaml            YOLO dataset file
```

## Installation

Requires **Python 3.11 or 3.12**, and Linux or macOS because the dataset is built from symbolic links. A CUDA GPU is recommended for training. Without one, the scripts use the CPU.

```bash
git clone --recurse-submodules <repository-url>
cd <repository-folder>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If you cloned without the submodule, run `git submodule update --init`.

### Model weights

- **YOLOv8:** download the starting weights into `models/`. The file must be a `-seg` model, because the plain `yolov8n.pt` trains a detector without masks.
  ```bash
  mkdir -p models
  curl -L -o models/yolov8n-seg.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-seg.pt
  ```
- **BiSeNetV2:** the Cityscapes weights are in `pretrained/`. The backbone weights download on the first run.

### Dataset

Download the camera images and camera labels of [UAVScenes](https://github.com/sijieaaa/UAVScenes) (for example `interval5_CAM_LIDAR.zip` and `interval5_CAM_label.zip`) into `data/`.

---

## Workflow

The numbers give the order within each stage. Scripts find their files from any folder and can be run again safely. Training settings are in `configs/yolov8_config.yaml` and `configs/bisenet_config.yaml`.

### Stage 1: Dataset preparation

| Script | Purpose |
|--------|---------|
| `01_prepare_dataset.py` | Extracts all `.zip` archives in `data/` and creates the dataset folders. |
| `02_split_dataset.py` | Matches images with masks by filename and links them into train/val/test (70/20/10, fixed seed). An existing split is kept. |
| `03_generate_yolo_labels.py` | Converts the color masks to YOLOv8 segmentation labels, using all but one CPU core. |
| `04_generate_yolo_config.py` | Writes `data.yaml` from the classes in `configs/yolo_classes.json`. |
| `05_verify_dataset_integrity.py` | Checks that every image has a YOLO label and reports mismatches. |
| `06_build_bisenet_symlinks.py` | Links the UAVScenes label ID masks for BiSeNetV2. |
| `07_generate_bisenet_filelists.py` | *Optional.* Writes file lists for the BiSeNet project's own training tools. |

```bash
for script in setup_scripts/0[1-6]_*.py; do python3 "$script" || break; done
```

### Stage 2: YOLOv8

| Script | Purpose |
|--------|---------|
| `06_verify_dataset_structure.py` | Checks folders, image–mask pairs and whether files can be read. |
| `07_convert_masks_to_yolo_remap.py` | *Optional.* Alternative label conversion that merges unlisted classes instead of treating them as background. |
| `08_train_yolo.py` | Trains the segmentation model and saves checkpoints under `outputs/`. |
| `09_evaluate_yolo_results.py` | Reports precision, recall and mAP for boxes and masks on the validation or test split. |
| `10_visualize_yolo_labels.py` | Draws the labels on the images for visual inspection. |

```bash
python3 yolo/06_verify_dataset_structure.py --dataset_path data/aerial_dataset
python3 yolo/08_train_yolo.py
python3 yolo/09_evaluate_yolo_results.py --split test
python3 yolo/10_visualize_yolo_labels.py \
    --labels data/aerial_dataset/test/labels \
    --images data/aerial_dataset/test/images \
    --output outputs/yolo_label_check
```

### Stage 3: BiSeNetV2

| Script | Purpose |
|--------|---------|
| `11_prepare_dataset.py` | Links the splits into `bisenet_dataset/`. |
| `12_remap_labels.py` | Converts the UAVScenes label IDs to the 9 training classes. The original masks stay unchanged. |
| `13_train_bisenet.py` | Trains BiSeNetV2 with its auxiliary outputs and saves the model to `weights/`. |

```bash
for script in bisenet_pipeline/1[1-3]_*.py; do python3 "$script" || break; done
```

### Stage 4: Fusing YOLO and BiSeNet (planned)

This stage is a design and is **not implemented yet**. The idea is to use YOLO for speed and BiSeNet for dense surface segmentation:

1. YOLO runs continuously on the incoming frames.
2. BiSeNet runs every 3 minutes to check and refine the result.
3. If YOLO finds nothing, BiSeNet runs immediately to catch missed regions.
4. The outputs of both models are combined for the landing decision.

A lightweight scheduler, a multiprocessing script or a ROS node could manage the loop.

---

## Classes

UAVScenes has label IDs from 0 to 25. Both models train on 9 classes:

| ID | Class | Also includes in the BiSeNetV2 labels |
|---|---|---|
| 0 | background | |
| 1 | roof | solar board, umbrella, transparent roof |
| 2 | dirt_motor_road | traffic barrier |
| 3 | paved_motor_road | airstrip, paved walk |
| 4 | river | |
| 5 | pool | |
| 6 | bridge | |
| 7 | container | car park, sedan, truck |
| 8 | green_field | wild field |

The rules are in `configs/cmap.py`. The standard YOLO labels (setup script 03) treat the merged classes as background, so results of the two models are not directly comparable.

## Limitations and next steps

- **Evaluation of BiSeNetV2:** there is no evaluation script yet, and training does not use the validation split.
- **Dataset split:** frames are split at random. Neighbouring video frames look alike, so scores can be too optimistic. Splitting by scene would be a stricter test.
- **Label rules:** using the same class merging for both models would make them comparable.
- **Fusion:** implementing stage 4.

## Data and credits

| Component | Source | License |
|---|---|---|
| Dataset | [UAVScenes](https://github.com/sijieaaa/UAVScenes) (Wang et al., ICCV 2025) | CC BY-NC-SA 4.0, academic use only |
| BiSeNetV2 code | [CoinCheung/BiSeNet](https://github.com/CoinCheung/BiSeNet) | MIT |
| YOLOv8 | [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
