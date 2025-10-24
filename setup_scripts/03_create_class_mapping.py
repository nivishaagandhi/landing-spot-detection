#!/usr/bin/env python3
"""
03_create_class_mapping.py

Dataset Class & Integrity Analysis:
- Recursively scans masks in aerial_dataset splits (train/val/test)
- Samples a configurable fraction of masks for faster processing
- Computes:
    - Unique class IDs present in the dataset
    - Image dimensions (width, height) statistics
- Skips missing or broken symlinks safely
- Outputs:
    - classes.json with unique class IDs
    - prints dataset statistics for review

Author: Nivishaa Gandhi
"""

import json
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image


# Configuration
DATASET_DIR = Path("../data/aerial_dataset")
OUTPUT_FILE = DATASET_DIR / "classes.json"
SAMPLE_RATIO = 0.05        # Fraction of masks to sample (5%)
DOWNSAMPLE_FACTOR = 8      # Read every 8th pixel to speed up class analysis


# Helper Functions
def collect_all_masks(dataset_dir: Path):
    """
    Collect all mask PNGs recursively from train/val/test splits.
    Handles cases where folder is named 'masks' or 'labels'.
    Returns a list of Path objects.
    """
    masks = []
    for split in ["train", "val", "test"]:
        split_dir = dataset_dir / split
        # Possible mask folders
        for mask_folder_name in ["masks", "labels"]:
            mask_dir = split_dir / mask_folder_name
            if mask_dir.exists():
                masks.extend(list(mask_dir.glob("*.png")))
                break  # stop after the first folder found
        else:
            print(f"[WARN] No mask folder found in split {split} (expected 'masks' or 'labels')")
    return [p for p in masks if p.exists()]



def extract_class_ids_and_dimensions(mask_paths):
    """
    Scan sampled masks to find unique class IDs and compute image dimensions
    Skips any missing or unreadable files
    """
    unique_classes = set()
    widths, heights = [], []

    for mask_path in tqdm(mask_paths, desc="Scanning sampled masks"):
        if not mask_path.exists():
            print(f"[WARN] Missing mask (skipping): {mask_path}")
            continue
        try:
            with Image.open(mask_path) as mask:
                arr = np.array(mask)[::DOWNSAMPLE_FACTOR, ::DOWNSAMPLE_FACTOR]
            unique_classes.update(np.unique(arr))
            widths.append(mask.width)
            heights.append(mask.height)
        except Exception as e:
            print(f"[ERROR] Failed to read mask {mask_path}: {e}")

    stats = {
        "num_masks_scanned": len(mask_paths),
        "unique_classes_found": len(unique_classes),
        "image_width_min": min(widths) if widths else 0,
        "image_width_max": max(widths) if widths else 0,
        "image_height_min": min(heights) if heights else 0,
        "image_height_max": max(heights) if heights else 0,
        "total_images_with_dimensions": len(widths)
    }

    return sorted([int(c) for c in unique_classes]), stats



# Main Execution
if __name__ == "__main__":
    print("Step 3 — Dataset Class & Integrity Analysis")

    # Step 1 — collect all masks
    all_masks = collect_all_masks(DATASET_DIR)
    total_masks = len(all_masks)
    print(f"Total masks found: {total_masks}")

    if total_masks == 0:
        raise RuntimeError("No masks found! Check the dataset and symlinks.")

    # Step 2 — sample a fraction for faster processing
    sample_size = max(100, int(SAMPLE_RATIO * total_masks))
    sampled_masks = random.sample(all_masks, sample_size)
    print(f"Sampling {sample_size}/{total_masks} masks ({SAMPLE_RATIO*100:.1f}%) for class analysis")

    # Step 3 — extract unique class IDs and image dimensions
    classes, stats = extract_class_ids_and_dimensions(sampled_masks)

    # Step 4 — save class mapping
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"classes": classes}, f, indent=4)

    # Step 5 — print statistics
    print(f"\nDataset Analysis Complete. Class mapping saved to {OUTPUT_FILE}")
    print("Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print(f"\nUnique classes detected: {classes}")
