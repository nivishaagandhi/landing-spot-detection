#!/usr/bin/env python3
"""
02_split_dataset.py

Splits dataset into train/val/test safely:
- Only includes valid image-mask pairs
- Prefixes filenames to avoid collisions
- Creates symlinks in a flat structure
- Fully idempotent
- Prints detailed statistics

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
    """Collect valid image-mask pairs with unique names to avoid collisions."""
    pairs = []
    for mask_path in tqdm(root_dir.rglob("*_label_id/*.png"), desc="Collecting image-mask pairs"):
        image_path = mask_path.parent.parent / (mask_path.parent.name.replace("_id", "_color")) / mask_path.name
        if mask_path.exists() and image_path.exists():
            # Create unique filename prefix from relative path
            prefix = "_".join(mask_path.parent.parent.relative_to(root_dir).parts)
            unique_name = f"{prefix}_{mask_path.name}"
            pairs.append((image_path.resolve(), mask_path.resolve(), unique_name))
    return pairs


def create_symlink(src: Path, dst: Path):
    """Safely create a symlink if it doesn't exist"""
    if not dst.exists():
        os.symlink(src, dst)
        return True
    return False


def split_and_link(pairs, dataset_dir: Path):
    """Split dataset and create symlinks with unique filenames."""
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
        label_dir = dataset_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        linked_count = 0
        for img_path, mask_path, unique_name in split_pairs:
            img_dst = img_dir / unique_name
            mask_dst = label_dir / unique_name
            if create_symlink(img_path, img_dst) and create_symlink(mask_path, mask_dst):
                linked_count += 1

        print(f"{split_name.upper()}: {linked_count} pairs linked -> {img_dir}, {label_dir}")



# Main
if __name__ == "__main__":
    print(f"Project root: {DATA_ROOT.resolve()}")
    print("Step 1 — discovering valid image/mask pairs...")
    pairs = collect_valid_pairs(DATA_ROOT)
    if not pairs:
        raise RuntimeError("No valid image-mask pairs found! Check folder structure.")

    print("Step 2 — creating symlinks into aerial_dataset splits...")
    split_and_link(pairs, DATASET_DIR)
    print("\nDataset split complete. Next: 03_create_class_mapping.py")
