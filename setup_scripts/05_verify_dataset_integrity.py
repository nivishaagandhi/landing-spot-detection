#!/usr/bin/env python3
"""
05_verify_dataset_integrity.py
------------------------------
- Verify YOLO image <-> label 1:1 correspondence for train, val, test.
- Works with .png/.jpg images and YOLO .txt labels.
- Reports counts, sample mismatches, and exits non-zero if mismatches found.

Author: Nivishaa Gandhi
"""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
AERIAL_DIR = PROJECT_ROOT / "data" / "aerial_dataset"

REPORT_SAMPLE = 10
IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg"]
LABEL_EXTENSION = ".txt"

def verify_split(split: str):
    img_dir = AERIAL_DIR / split / "images"
    lbl_dir = AERIAL_DIR / split / "labels"

    # Check directories exist
    if not img_dir.exists() or not lbl_dir.exists():
        print(f"[ERROR] Missing directory for {split}: {img_dir} or {lbl_dir}")
        return False

    # Collect image and label files
    imgs = sorted([p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    lbls = sorted([p.stem for p in lbl_dir.iterdir() if p.suffix.lower() == LABEL_EXTENSION])

    set_imgs = set(imgs)
    set_lbls = set(lbls)

    missing_labels = sorted(list(set_imgs - set_lbls))
    extra_labels = sorted(list(set_lbls - set_imgs))

    print(f"\n{split.upper()}")
    print(f"Images: {len(imgs)}   Labels: {len(lbls)}")
    
    if not missing_labels and not extra_labels:
        print("All image-label pairs match")
        return True

    if missing_labels:
        print(f"Missing labels for {len(missing_labels)} images. Sample: {missing_labels[:REPORT_SAMPLE]}")
    if extra_labels:
        print(f"Extra labels without images: {len(extra_labels)}. Sample: {extra_labels[:REPORT_SAMPLE]}")
    
    return False

def main():
    print("Verifying dataset integrity for train/val/test splits\n")
    ok = True
    for split in ("train", "val", "test"):
        ok = verify_split(split) and ok

    if not ok:
        print("\nDataset integrity checks FAILED. Please fix the issues above")
        sys.exit(1)
    else:
        print("\nDataset integrity verified! Ready for YOLO training")

if __name__ == "__main__":
    main()
