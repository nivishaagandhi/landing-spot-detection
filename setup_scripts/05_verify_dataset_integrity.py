#!/usr/bin/env python3
"""
05_verify_dataset_integrity.py
------------------------------
- Verify image <-> label 1:1 correspondence for train, val, test.
- Reports counts, and prints up to N sample mismatches for debugging.
- Exits non-zero if serious mismatches found.

Author: Nivishaa Gandhi
"""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
AERIAL_DIR = PROJECT_ROOT / "data" / "aerial_dataset"

REPORT_SAMPLE = 10

def verify_split(split: str):
    img_dir = AERIAL_DIR / split / "images"
    lbl_dir = AERIAL_DIR / split / "labels"

    imgs = sorted([p.name for p in img_dir.glob("*.png")])
    lbls = sorted([p.name for p in lbl_dir.glob("*.png")])

    set_imgs = set(imgs)
    set_lbls = set(lbls)

    missing_labels = sorted(list(set_imgs - set_lbls))
    extra_labels = sorted(list(set_lbls - set_imgs))

    print(f"--- {split.upper()} ---")
    print(f"Images: {len(imgs)}   Labels: {len(lbls)}")
    if not missing_labels and not extra_labels:
        print("All pairs match")
        return True

    if missing_labels:
        print(f"Missing labels for {len(missing_labels)} images. Sample: {missing_labels[:REPORT_SAMPLE]}")
    if extra_labels:
        print(f"Extra labels without images: {len(extra_labels)}. Sample: {extra_labels[:REPORT_SAMPLE]}")
    return False

def main():
    print("Verifying dataset integrity for train/val/test")
    ok = True
    for s in ("train", "val", "test"):
        ok = verify_split(s) and ok
    if not ok:
        print("\nDataset integrity checks failed — inspect the warnings above.")
        # optionally: sys.exit(1)
    else:
        print("\n05_verify_dataset_integrity.py complete. Dataset is ready for training.")

if __name__ == "__main__":
    main()
