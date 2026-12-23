#!/usr/bin/env python3
"""
04_generate_yolo_config.py
--------------------------
Generates YOLOv8 segmentation dataset YAML for training.

Reads:
    configs/yolo_classes.json

Writes:
    data/aerial_dataset/data.yaml

YAML structure:
    path: <dataset_root>
    train: train/images
    val: val/images
    test: test/images
    nc: <num_classes>
    names: [class0, class1, ...]

Author: Nivisha Gandhi
"""

import json
from pathlib import Path
import yaml

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_DIR = PROJECT_ROOT / "data" / "aerial_dataset"

CLASSES_JSON = PROJECT_ROOT / "configs" / "yolo_classes.json"
OUT_YAML = DATASET_DIR / "data.yaml"

# Main function
def main():
    # Check classes file
    if not CLASSES_JSON.exists():
        print(f"[ERROR] Missing {CLASSES_JSON}. It should be part of the repository.")
        return

    # Load classes JSON
    with open(CLASSES_JSON, "r") as f:
        data = json.load(f)

    classes_dict = data["classes"]  # dict { "0": {"name": ...}, "1": {...}, ... }
    class_ids = sorted(classes_dict.keys(), key=lambda x: int(x))
    
    # Extract ordered class names
    names = [classes_dict[cid]["name"] for cid in class_ids]

    # Prepare YAML content
    yaml_content = {
        "path": str(DATASET_DIR),  # absolute, so YOLO finds it from any folder
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(names),
        "names": names
    }

    # Ensure dataset folder exists
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Write YAML file
    with open(OUT_YAML, "w") as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"\nWrote YOLO config --> {OUT_YAML}")
    print(f"Classes ({len(names)}): {names}")

# Main
if __name__ == "__main__":
    main()
