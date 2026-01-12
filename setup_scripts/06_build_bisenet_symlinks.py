#!/usr/bin/env python3
"""
06_build_bisenet_symlinks.py

creates BiSeNetV2-compatible label symlinks by matching RGB 
images to UAVScenes label_id masks using filename stems.

- Fully interval agnostic: finds any directory ending with '_CAM_label_id'
- Works with any number of intervals
- Portable: paths relative to this script
- Images are already split under aerial_dataset/{train,val,test}/images
- Uses symbolic links only (no data duplication)
- Idempotent

Author: Nivishaa Gandhi
"""

import logging
from pathlib import Path

# Portable Configuration
# Project root (folder containing this script's parent)
PROJECT_ROOT = Path(__file__).resolve().parent.parent / "data"

AERIAL_DATASET = PROJECT_ROOT / "aerial_dataset"

# Scan the entire data folder
LABEL_ROOT = PROJECT_ROOT  

IMAGE_EXT = ".jpg"
LABEL_EXT = ".png"

LABEL_DIR_SUFFIX = "_CAM_label_id"

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)

# Index all Label Files (interval agnostic)
def build_label_index():
    """
    Builds a mapping:
        { filename_stem : full_path_to_label_png }

    Searches recursively for any directory that ends with '_CAM_label_id',
    regardless of interval number.
    """
    index = {}

    # Recursively find all label directories across all intervals
    for d in LABEL_ROOT.rglob(f"*{LABEL_DIR_SUFFIX}"):
        if not d.is_dir():
            continue

        for label_file in d.glob(f"*{LABEL_EXT}"):
            stem = label_file.stem

            if stem in index:
                logging.warning(
                    f"Duplicate label stem detected: {stem} "
                    f"(keeping first occurrence)"
                )
                continue

            index[stem] = label_file

    logging.info(f"Indexed {len(index)} label masks across all intervals")
    return index

# Link labels for each split 
def process_split(split: str, label_index: dict):
    """
    Creates label symlinks for a given dataset split.
    """
    img_dir = AERIAL_DATASET / split / "images"
    lbl_out = AERIAL_DATASET / split / "labels"

    lbl_out.mkdir(parents=True, exist_ok=True)

    images = list(img_dir.glob(f"*{IMAGE_EXT}"))
    logging.info(f"{split}: Found {len(images)} images")

    matched = 0
    missing = 0

    for img in images:
        stem = img.stem

        if stem not in label_index:
            logging.warning(f"{split}: No label for image {img.name}")
            missing += 1
            continue

        label_src = label_index[stem]
        label_dst = lbl_out / f"{stem}{LABEL_EXT}"

        if not label_dst.exists():
            label_dst.symlink_to(label_src)

        matched += 1

    logging.info(
        f"{split}: linked {matched} labels, {missing} missing"
    )

# Main
if __name__ == "__main__":
    label_index = build_label_index()

    for split in ["train", "val", "test"]:
        process_split(split, label_index)

    logging.info("BiSeNet label symlink creation complete.")
