#!/usr/bin/env python3
"""
08_train_yolo.py
----------------
Trains YOLOv8 segmentation model on the aerial dataset.

This script:
- Loads the YOLOv8 model (weights specified in the config)
- Reads training parameters from a YAML config
- Uses GPU if available, otherwise falls back to CPU
- Trains the model on the specified train/val dataset
- Saves checkpoints and training results automatically

Author: Nivisha Gandhi
"""

import torch
from pathlib import Path
import yaml
from ultralytics import YOLO

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # root of project
CONFIG_YAML = PROJECT_ROOT / "configs" / "yolov8_config.yaml"  # YAML config

# Helper: Load YAML config
def load_config(yaml_path: Path):
    """Load the training configuration from YAML."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML config not found: {yaml_path}")
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

# Main Training Function
def train_yolo():
    # Load config
    cfg = load_config(CONFIG_YAML)
    print(f"[INFO] Using YOLO config: {CONFIG_YAML}")

    # Detect device
    device = cfg["training"].get("device", 0) if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Training on device: {device}")

    # Load YOLO model
    model_name = cfg["model"]["weights"] if "weights" in cfg["model"] else "yolov8n-seg.pt"
    model_path = PROJECT_ROOT / model_name
    if not model_path.exists():
        raise FileNotFoundError(
            f"YOLO weights not found: {model_path}. See 'Model weights' in README.md."
        )
    print(f"[INFO] Loading YOLOv8 model from {model_path}...")
    model = YOLO(str(model_path))

    # Dataset paths
    data_yaml_path = PROJECT_ROOT / cfg["data"]["yaml_path"]
    if not data_yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml_path}")
    print(f"[INFO] Using dataset: {data_yaml_path}")

    # Training hyperparameters
    epochs = cfg["training"].get("epochs", 50)
    batch_size = cfg["training"].get("batch_size", 8)
    img_size = cfg["model"].get("img_size", 640)
    optimizer = cfg["training"].get("optimizer", "Adam")
    lr = cfg["training"].get("lr", 0.001)
    save_dir = PROJECT_ROOT / cfg["training"].get("save_dir", "outputs/yolo_detections")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Start training
    print(f"[INFO] Starting training for {epochs} epochs, batch_size={batch_size}, img_size={img_size}")
    model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        optimizer=optimizer,
        lr0=lr,
        device=device,
        save=True,
        project=str(save_dir),
        name="yolo_seg_train",
        exist_ok=True
    )

# Main
if __name__ == "__main__":
    train_yolo()
