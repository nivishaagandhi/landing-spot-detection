#!/usr/bin/env python3
"""
03_create_class_mapping.py

Converts COLOR segmentation masks into YOLO-compatible GRAYSCALE class-ID masks.

Pipeline summary:
- Input per split:
      data/aerial_dataset/<split>/color_labels/*.png

- Output per split:
      data/aerial_dataset/<split>/labels/*.png
      (each pixel = class ID 0–8)

- Also writes:
      configs/yolo_classes.json --> human-readable YOLO class definitions

- Uses colormap from:
      configs/cmap.py

Key features:
- Reads color PNGs and maps each pixel to the nearest known class RGB
- Vectorized for speed; only unique RGBs are processed per mask
- No damage to original color masks
- Idempotent

Author: Nivishaa Gandhi
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


# 1. Ensuring project root is importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import color map
from configs.cmap import cmap


# 2. Paths
DATASET_ROOT = PROJECT_ROOT / "data" / "aerial_dataset"
CONFIGS_DIR = PROJECT_ROOT / "configs"
CLASSES_JSON_PATH = CONFIGS_DIR / "yolo_classes.json"

OVERWRITE = False   # Set to True to regenerate grayscale masks every run

# 3. Prepare colormap arrays
# cmap structure: { id: { "name": "...", "RGB": [R,G,B] } }

CLASS_IDS = sorted(cmap.keys())
# Shape: (num_classes, 3)
CLASS_RGB = np.array([cmap[c]["RGB"] for c in CLASS_IDS], dtype=np.float32)

# Exact RGB lookup table
CLASS_LOOKUP = {tuple(cmap[c]["RGB"]): c for c in CLASS_IDS}


# 4. Convert a color mask --> grayscale class-id mask
def convert_color_mask_to_id(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Convert an RGB mask (H,W,3) into a YOLO class-ID mask (H,W).

    Each pixel:
      - If its RGB is in cmap, return that class ID
      - Otherwise, assign nearest class via Euclidean RGB distance
    """
    H, W, _ = mask_rgb.shape

    pixels_flat = mask_rgb.reshape(-1, 3)
    unique_colors, inverse_idx = np.unique(
        pixels_flat, axis=0, return_inverse=True
    )

    color_to_id = {}

    for rgb in unique_colors:
        tup = tuple(rgb.tolist())

        # Exact match
        if tup in CLASS_LOOKUP:
            color_to_id[tup] = CLASS_LOOKUP[tup]
            continue

        # Nearest class fallback
        dists = np.linalg.norm(CLASS_RGB - rgb.astype(np.float32), axis=1)
        nearest_class = CLASS_IDS[np.argmin(dists)]
        color_to_id[tup] = nearest_class

    # Reconstruct full id mask
    id_values = np.array([color_to_id[tuple(c)] for c in unique_colors], dtype=np.uint8)
    id_mask = id_values[inverse_idx].reshape(H, W)

    return id_mask


# 5. Process split folders (train/val/test)
def process_split(split_name: str):
    # Convert all color masks in one split into grayscale ID masks
    split_dir = DATASET_ROOT / split_name
    color_dir = split_dir / "color_labels"
    output_dir = split_dir / "labels"

    if not color_dir.exists():
        print(f"[WARN] Missing folder: {color_dir} — skipping {split_name}.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    mask_paths = sorted(color_dir.glob("*.png"))
    if not mask_paths:
        print(f"[WARN] No color masks found in {color_dir}")
        return

    print(f"\n[{split_name.upper()}] Converting {len(mask_paths)} masks --> grayscale label_ids")

    for mask_path in tqdm(mask_paths, desc=f"{split_name}"):
        out_path = output_dir / mask_path.name

        if out_path.exists() and not OVERWRITE:
            continue

        mask_img = np.array(Image.open(mask_path).convert("RGB"))
        id_mask = convert_color_mask_to_id(mask_img)

        Image.fromarray(id_mask, mode="L").save(out_path)

    print(f"[{split_name.upper()}] Saved {len(mask_paths)} grayscale masks --> {output_dir}")


# 6. Save YOLO-readable class metadata JSON
def save_classes_json():
    """
    Saves configs/yolo_classes.json
    (Used only for preprocessing & documentation)
    """
    CLASSES_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    classes_info = {
        "description": (
            "YOLOv8 segmentation class definitions.\n"
            "This file is used during preprocessing to convert COLOR masks "
            "into grayscale class-ID masks.\n"
            "YOLO does NOT read this file during training."
        ),
        "num_classes": len(CLASS_IDS),
        "classes": {
            str(cid): {
                "name": cmap[cid]["name"],
                "rgb": cmap[cid]["RGB"],
                "notes": (
                    f"Grayscale pixel value '{cid}' in label_ids masks "
                    f"corresponds to class '{cmap[cid]['name']}'."
                )
            }
            for cid in CLASS_IDS
        },
        "notes": {
            "usage": "Preprocessing scripts use this to map RGB --> class IDs.",
            "yolo_behavior": "YOLO reads only label_ids/*.png grayscale masks.",
            "example": "If a pixel has RGB matching class 3, it becomes value 3 in the grayscale mask.",
        }
    }

    with open(CLASSES_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(classes_info, f, indent=4)

    print(f"\nSaved YOLO class definitions --> {CLASSES_JSON_PATH}")


# 7. Main entry point
if __name__ == "__main__":
    print("YOLO Mask Generation Script")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset root : {DATASET_ROOT}\n")

    for split in ["train", "val", "test"]:
        process_split(split)

    save_classes_json()

    print("\nAll done! Next, run 04_generate_yolo_config.py and start YOLOv8 training.")
    