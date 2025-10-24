#!/usr/bin/env python3
"""
04_generate_yolo_config.py
--------------------------
- Writes data/aerial_dataset/data.yaml for YOLOv8 (segmentation or detection).
- Expects classes.json created by previous step.
- Format:
    path: <aerial_dataset>
    train: train/images
    val: val/images
    test: test/images
    nc: <num_classes>
    names: {0: 'class_0', 1: 'class_1', ...}

Author: Nivishaa Gandhi
"""

import json
from pathlib import Path
import yaml
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
AERIAL_DIR = PROJECT_ROOT / "data" / "aerial_dataset"
CLASS_FILE = AERIAL_DIR / "classes.json"
OUT_FILE = AERIAL_DIR / "data.yaml"

def main():
    if not CLASS_FILE.exists():
        print("classes.json not found. Run 03_create_class_mapping.py first.")
        return

    with open(CLASS_FILE, "r") as f:
        data = json.load(f)
    classes = data.get("classes", [])
    nc = len(classes)
    # YOLO expects names mapping where keys are integer indices 0..nc-1
    # Mapping them to class_<id> where id is original label value to be explicit.
    names = {i: f"class_{classes[i]}" for i in range(nc)}

    content = {
        "path": str(AERIAL_DIR),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": nc,
        "names": names
    }

    with open(OUT_FILE, "w") as f:
        yaml.dump(content, f, default_flow_style=False)

    print(f"Wrote YOLO config to {OUT_FILE}")
    print(f"nc={nc} names sample: {names}")
    print("\n04_generate_yolo_config.py complete. Run 05_verify_dataset_integrity.py next.")

if __name__ == "__main__":
    main()
