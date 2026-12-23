#!/usr/bin/env python3
"""
12_remap_labels.py
------------------
Remaps UAVScenes label IDs or colors to the training class IDs (0-8).

Reads:  data/aerial_dataset/bisenet_dataset/<split>/masks
Writes: data/aerial_dataset/bisenet_dataset/<split>/masks_remapped

The original masks are not changed. The rules are in configs/cmap.py.

Author: Nivisha Gandhi
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Auto add project root for imports
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from configs.cmap import ids_to_training_ids, rgb_to_class

# Define dataset paths
DATASET_DIR = ROOT_DIR / "data" / "aerial_dataset" / "bisenet_dataset"
SPLITS = ["train", "val", "test"]

def remap_mask(mask_path: Path, output_path: Path):
    """Convert one mask (label IDs or RGB colors) to training class IDs 0-8."""
    img = Image.open(mask_path)

    if img.mode == "L":
        # UAVScenes *_CAM_label_id mask: each pixel is already a label ID (0-25)
        new_mask = ids_to_training_ids(np.array(img))
    else:
        # Color mask
        new_mask = rgb_to_class(np.array(img.convert("RGB")))

    Image.fromarray(new_mask).save(output_path)


def main():
    print("[INFO] Starting remap from UAVScenes to BiSeNet compatible labels...")
    print(f"[INFO] Dataset root: {DATASET_DIR}")

    if not DATASET_DIR.exists():
        print(f"[ERROR] Dataset not found at: {DATASET_DIR}")
        sys.exit(1)

    for split in SPLITS:
        mask_dir = DATASET_DIR / split / "masks"
        if not mask_dir.exists():
            print(f"[WARN] Skipping {split} — missing {mask_dir}")
            continue

        out_dir = mask_dir.parent / "masks_remapped"
        out_dir.mkdir(parents=True, exist_ok=True)

        mask_files = list(mask_dir.glob("*.png"))
        print(f"[INFO] Processing {split} ({len(mask_files)} masks)...")

        for i, mask_path in enumerate(mask_files, 1):
            out_path = out_dir / mask_path.name
            remap_mask(mask_path, out_path)
            if i % 50 == 0 or i == len(mask_files):
                print(f"--> {i}/{len(mask_files)} masks processed")

        print(f"Saved remapped masks to {out_dir}")

    print("\n[INFO] All splits processed successfully!")


if __name__ == "__main__":
    main()
