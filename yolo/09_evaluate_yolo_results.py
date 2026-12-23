#!/usr/bin/env python3
"""
09_evaluate_yolo_results.py
---------------------------
Evaluates a trained YOLOv8 segmentation model.

This script:
    - Loads the best checkpoint written by 08_train_yolo.py (or the one given by --weights)
    - Evaluates it on the validation or test split
    - Prints precision, recall and mAP for boxes and masks, and saves plots

Usage:
    python3 09_evaluate_yolo_results.py --split test

Author: Nivisha Gandhi
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML = PROJECT_ROOT / "configs" / "yolov8_config.yaml"


def evaluate(weights: Path, data_yaml: Path, args):
    """Run the evaluation and print the metrics."""
    for path in (weights, data_yaml):
        if not path.is_file():
            sys.exit(f"[ERROR] File not found: {path}")

    print(f"[INFO] Evaluating {weights} on the {args.split} split...")
    model = YOLO(str(weights))
    results = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.img_size,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        conf=args.conf,
        iou=args.iou,
        project=str(PROJECT_ROOT / "outputs" / "yolo_evaluation"),
        name=args.split,
        exist_ok=True,
        plots=True
    )

    print("[INFO] Key metrics (B = boxes, M = masks):")
    for name, value in results.results_dict.items():
        print(f"  {name}: {value:.4f}")


def main():
    with open(CONFIG_YAML, "r") as f:
        cfg = yaml.safe_load(f)
    trained = PROJECT_ROOT / cfg["training"]["save_dir"] / "yolo_seg_train" / "weights" / "best.pt"

    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 segmentation model.")
    parser.add_argument("--weights", type=Path, default=trained, help="Path to the trained model")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--img_size", type=int, default=cfg["model"]["img_size"],
                        help="Image size (default: same as in training)")
    parser.add_argument("--batch", type=int, default=4)
    # mAP needs the low-confidence predictions too, so this stays far below the inference threshold
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=cfg["model"]["iou_threshold"],
                        help="IoU threshold for non-maximum suppression")
    args = parser.parse_args()

    evaluate(args.weights, PROJECT_ROOT / cfg["data"]["yaml_path"], args)


if __name__ == "__main__":
    main()
