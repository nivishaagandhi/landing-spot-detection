#!/usr/bin/env python3
"""
02_split_dataset.py

Splits dataset into train/val/test safely:
- Only includes valid image-mask pairs
- Prefixes filenames to avoid collisions
- Creates symlinks in a flat structure
- Idempotent

Author: Nivishaa Gandhi
"""

import os
import random
from pathlib import Path
from tqdm import tqdm


# Config
DATA_ROOT = Path("../data")     # Raw dataset root
DATASET_DIR = DATA_ROOT / "aerial_dataset"
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED = 42
random.seed(SEED)


# Helpers
def collect_valid_pairs(root_dir: Path):
    # Collect valid image-mask pairs using filename matching
    
    # Step 1: index all images
    print("Indexing images...")
    image_map = {}  # key = timestamp, value = full image path

    for img_path in tqdm(root_dir.rglob("*.jpg"), desc="Scanning images"):
        ts = img_path.stem
        image_map[ts] = img_path.resolve()

    print(f"Total images indexed: {len(image_map)}")

    # Step 2: match masks to images
    print("Collecting mask-image pairs...")
    pairs = []
    missing_count = 0

    mask_paths = list(root_dir.rglob("*/interval*_CAM_label_color/*.png"))

    for mask_path in tqdm(mask_paths, desc="Matching masks"):
        ts = mask_path.stem
        
        if ts not in image_map:
            missing_count += 1
            continue

        image_path = image_map[ts]

        # Keep original filenames for symlinks
        image_name = image_path.name
        mask_name = mask_path.name

        pairs.append((image_path.resolve(), mask_path.resolve(), image_name, mask_name))

    print(f"\nTotal masks: {len(mask_paths)}")
    print(f"Matched pairs: {len(pairs)}")
    print(f"Missing matches: {missing_count}")

    return pairs


def create_symlink(src: Path, dst: Path):
    # Create a symlink if it doesn't exist
    if not dst.exists():
        os.symlink(src, dst)
        return True
    return False


def split_and_link(pairs, dataset_dir: Path):
    # Split dataset and create symlinks with clean filenames
    random.shuffle(pairs)
    n_total = len(pairs)
    n_train = int(SPLIT_RATIOS["train"] * n_total)
    n_val = int(SPLIT_RATIOS["val"] * n_total)

    splits = {
        "train": pairs[:n_train],
        "val": pairs[n_train:n_train+n_val],
        "test": pairs[n_train+n_val:]
    }

    print(f"\nTotal valid pairs: {n_total}")

    for split_name, split_pairs in splits.items():
        img_dir = dataset_dir / split_name / "images"
        label_dir = dataset_dir / split_name / "color_labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        linked_count = 0

        for img_path, mask_path, image_name, mask_name in split_pairs:

            # Image symlink
            dst_img = img_dir / image_name
            if not dst_img.exists():
                dst_img.symlink_to(img_path)
            
            # Mask symlink
            dst_mask = label_dir / mask_name
            if not dst_mask.exists():
                dst_mask.symlink_to(mask_path)

            linked_count += 1

        print(f"{split_name.upper()}: {linked_count} pairs linked --> {img_dir}, {label_dir}")



# Main
if __name__ == "__main__":
    print(f"Project root: {DATA_ROOT.resolve()}")
    print("Step 1: discovering valid image/mask pairs...")
    pairs = collect_valid_pairs(DATA_ROOT)
    if not pairs:
        raise RuntimeError("No valid image-mask pairs found! Check folder structure.")

    print("Step 2: creating symlinks into aerial_dataset splits...")
    split_and_link(pairs, DATASET_DIR)
    print("\nDataset split complete. Next: 03_create_class_mapping.py")
