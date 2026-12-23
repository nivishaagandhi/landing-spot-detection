#!/usr/bin/env python3
"""
11_prepare_dataset.py

Prepares the dataset for BiSeNetV2 training & inference.

Uses existing folder structure:
    data/aerial_dataset/
        ├── train/
        │   ├── images/
        │   ├── labels/ (.png masks linked by setup_scripts/06)
        ├── val/
        │   ├── images/
        │   ├── labels/
        └── test/
            ├── images/
            ├── labels/

Creates symbolic links
Outputs to: data/aerial_dataset/bisenet_dataset/

Author: Nivisha Gandhi
"""

import sys
from pathlib import Path


# Root paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT_DIR / "data" / "aerial_dataset"
OUTPUT_DIR = DATASET_ROOT / "bisenet_dataset"

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Create Symbolic links
def create_symlink(src: Path, dst: Path):
    """
    Creates a symbolic link from src --> dst safely.
    If dst exists but points elsewhere, it is replaced.
    """
    try:
        # is_symlink() also catches links whose target no longer exists
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() and dst.resolve() == src.resolve():
                print(f"[OK] Symlink already exists: {dst} --> {src}")
                return
            dst.unlink()  # remove old or invalid link

        dst.symlink_to(src, target_is_directory=True)
        print(f"[LINKED] {dst} --> {src}")
    except Exception as e:
        print(f"[ERROR] Failed linking {src} --> {dst}: {e}")


def verify_split(split_path: Path):
    """
    Verifies that images and masks exist and counts them.
    """
    img_dir = split_path / "images"
    mask_dir = split_path / "labels"

    if not img_dir.exists() or not mask_dir.exists():
        print(f"[WARN] Missing folders under {split_path.name}, skipping this split.")
        return False

    img_count = sum(p.suffix.lower() in IMAGE_EXTENSIONS for p in img_dir.iterdir())
    mask_count = len(list(mask_dir.glob("*.png")))

    if img_count == 0 or mask_count == 0:
        print(f"[WARN] Empty split: {split_path.name} (images={img_count}, masks={mask_count})")
        return False

    print(f"[INFO] Split '{split_path.name}': {img_count} images, {mask_count} masks")
    return True


def main():
    print("\n[INFO] Starting dataset preparation for BiSeNetV2 (symlink mode)...")

    if not DATASET_ROOT.exists():
        print(f"[ERROR] Dataset root not found: {DATASET_ROOT}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        split_path = DATASET_ROOT / split
        if not verify_split(split_path):
            continue

        src_images = split_path / "images"
        src_masks = split_path / "labels"

        dest_split = OUTPUT_DIR / split
        dest_split.mkdir(parents=True, exist_ok=True)

        dest_images = dest_split / "images"
        dest_masks = dest_split / "masks"

        create_symlink(src_images, dest_images)
        create_symlink(src_masks, dest_masks)

    print(f"\n[INFO] BiSeNet dataset successfully prepared at: {OUTPUT_DIR}")
    print("[INFO] All splits linked. Dynamic resizing will occur during training.\n")
    print("Tip: input_height and input_width in configs/bisenet_config.yaml set the resolution.\n")


# Main

if __name__ == "__main__":
    main()
