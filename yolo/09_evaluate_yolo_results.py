#!/usr/bin/env python3
"""
evaluate_yolo_seg.py

Evaluates a YOLOv8 segmentation model on a given dataset.

This script:
    - Loads a trained YOLOv8 segmentation model.
    - Reads dataset paths from a YAML file (train/val/test splits).
    - Evaluates model performance on the validation split.
    - Prints metrics (mAP, IoU) and optionally plots predictions.

Author: Nivishaa Gandhi
"""

from pathlib import Path
from ultralytics import YOLO
import sys

# CONFIGURATION

# Path to trained YOLOv8 segmentation model
MODEL_PATH = "../models/yolov8n.pt"  # change if needed

# Path to dataset YAML file (same format used during training)
DATA_YAML = "../data/aerial_dataset/data.yaml"

# Device: 'cpu' or 'cuda'
DEVICE = "cuda"

# Batch size for evaluation
BATCH_SIZE = 4

# Image size (pixels) for evaluation
IMG_SIZE = 640

# Confidence threshold for detection
CONF_THRESHOLD = 0.25

# IoU threshold for evaluation metrics
IOU_THRESHOLD = 0.5


# HELPER FUNCTIONS

def check_files_exist():
    """
    Ensures the model file and dataset YAML exist.
    """
    if not Path(MODEL_PATH).is_file():
        sys.exit(f"[ERROR] Model file not found: {MODEL_PATH}")

    if not Path(DATA_YAML).is_file():
        sys.exit(f"[ERROR] Dataset YAML file not found: {DATA_YAML}")

def eval_yolo_model():
    """
    Evaluates the YOLOv8 segmentation model on the validation split.
    """
    # Check required files
    check_files_exist()

    # Load the trained YOLOv8 segmentation model
    print(f"[INFO] Loading YOLOv8 model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # Perform validation/evaluation
    print(f"[INFO] Evaluating model on validation split...")
    results = model.val(
        data=DATA_YAML,           # Dataset YAML file
        imgsz=IMG_SIZE,           # Resize images to this size
        batch=BATCH_SIZE,
        device=DEVICE,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        verbose=True,
        plots=True                # Set to True to generate plots of predictions
    )

    print("[INFO] Evaluation complete.")
    print("[INFO] Key metrics:")
    print(results.metrics)        # Dictionary with mAP, precision, recall, IoU, etc.


# MAIN ENTRY

if __name__ == "__main__":
    eval_yolo_model()
