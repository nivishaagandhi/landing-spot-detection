#!/usr/bin/env python3
"""
12_remap_labels.py
------------------
Remaps UAVScene / aerial dataset label colors & IDs into BiSeNet-compatible IDs (0–8).
It reads all mask images (in data/aerial_dataset/bisenet_dataset/*/masks),
maps colors using configs/cmap.py logic, and overwrites them with remapped IDs.


Author: Nivishaa Gandhi
"""

import os
from pathlib import Path
import numpy as np
from PIL import Image
import sys

# Auto add project root for imports
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from configs.cmap import rgb2id, remap_class_id, cmap  # type: ignore

# Define dataset paths
DATASET_DIR = ROOT_DIR / "data" / "aerial_dataset" / "bisenet_dataset"
SPLITS = ["train", "val", "test"]

def remap_mask(mask_path: Path, output_path: Path):
    """Convert RGB mask to remapped class ID mask."""
    img = np.array(Image.open(mask_path).convert("RGB"))
    h, w, _ = img.shape
    new_mask = np.zeros((h, w), dtype=np.uint8)

    # Map each pixel
    for rgb_tuple, class_id in rgb2id.items():
        matches = np.all(img == rgb_tuple, axis=-1)
        new_mask[matches] = remap_class_id(class_id, rgb_tuple)

    # Handle unknown colors
    unique_rgbs = np.unique(img.reshape(-1, 3), axis=0)
    for rgb in unique_rgbs:
        rgb_t = tuple(rgb.tolist())
        if rgb_t not in rgb2id:
            cid = remap_class_id(-1, rgb)
            new_mask[np.all(img == rgb_t, axis=-1)] = cid

    Image.fromarray(new_mask, mode="L").save(output_path)


def main():
    print(f"[INFO] Starting remap from UAVScene to BiSeNet compatible labels...")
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
                print(f"-->{i}/{len(mask_files)} masks processed")

        print(f"Saved remapped masks to {out_dir}")

    print("\n[INFO] All splits processed successfully!")


if __name__ == "__main__":
    main()
