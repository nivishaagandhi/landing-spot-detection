#!/usr/bin/env python3
"""
07_convert_masks_to_yolo_remap.py
---------------------------------
Description:
    Converts segmentation masks into YOLOv8 segmentation format (.txt files).
    Each pixel's class ID is remapped to one of the 9 valid YOLO classes
    using the color map defined in configs/cmap.py.

    Output text files are saved in the corresponding 'yolo_labels' folder.

Requirements:
    - cmap.py must be importable (ensure it's in 'configs' folder)
    - Dataset verified using 06_verify_dataset_structure.py

Usage:
    python3 07_convert_masks_to_yolo_remap.py --dataset_path ../data/aerial_dataset

Author: Nivishaa Gandhi
"""

import os
import cv2
import argparse
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm

import sys
from pathlib import Path

# Add project root to Python path so "configs" can be imported
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]  # yolo/ -> project root
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Import cmap helper functions
from configs.cmap import rgb2id, remap_class_id, id2rgb

# Logging
def setup_logger():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "convert_masks_to_yolo_remap.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


# Utility functions
def get_split_paths(dataset_path: Path):
    """Return (images, labels, yolo_labels) folder paths for all splits."""
    splits = ["train", "val", "test"]
    paths = {}
    for split in splits:
        base = dataset_path / split
        paths[split] = {
            "images": base / "images",
            "labels": base / "labels",
            "yolo_labels": base / "yolo_labels"
        }
        paths[split]["yolo_labels"].mkdir(exist_ok=True)
    return paths


def convert_mask_to_yolo(mask_path: Path, output_path: Path, image_size=None):
    """
    Converts a segmentation mask (color or ID) into YOLO segmentation format.
    - Reads mask as RGB or grayscale
    - Remaps unknown classes
    - Writes YOLO format labels
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Failed to read mask: {mask_path}")

    # If mask is RGB, map to IDs using rgb2id mapping
    if len(mask.shape) == 3:
        h, w, _ = mask.shape
        mask_flat = mask.reshape(-1, 3)
        ids = np.zeros(mask_flat.shape[0], dtype=np.uint8)

        for i, rgb in enumerate(mask_flat):
            rgb_tuple = tuple(rgb.tolist())
            if rgb_tuple in rgb2id:
                ids[i] = rgb2id[rgb_tuple]
            else:
                ids[i] = remap_class_id(-1, rgb)
        mask_ids = ids.reshape(h, w)
    else:
        # Grayscale mask (assumed to contain class IDs)
        mask_ids = np.vectorize(remap_class_id)(mask)

    # Create YOLO polygons for each class
    yolo_lines = []
    unique_classes = np.unique(mask_ids)

    for class_id in unique_classes:
        if class_id == 0:  # Skip background
            continue

        binary_mask = (mask_ids == class_id).astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if len(cnt) < 3:  # skip tiny artifacts
                continue

            # Normalize polygon points to [0,1] relative to image size
            h, w = mask_ids.shape
            normalized = []
            for p in cnt.squeeze():
                x, y = p[0] / w, p[1] / h
                normalized.extend([x, y])

            line = f"{class_id} " + " ".join(f"{x:.6f}" for x in normalized)
            yolo_lines.append(line)

    # Write to .txt file
    with open(output_path, "w") as f:
        f.write("\n".join(yolo_lines))

    return len(yolo_lines), len(unique_classes)


# Main
def main(dataset_path: str):
    logger = setup_logger()
    base_path = Path(dataset_path)

    logger.info(f"Converting masks in: {base_path.resolve()}")
    split_paths = get_split_paths(base_path)

    total_files = 0
    total_converted = 0

    for split, paths in split_paths.items():
        labels_dir = paths["labels"]
        yolo_dir = paths["yolo_labels"]

        logger.info(f"\nProcessing split: {split}")
        label_files = sorted([f for f in labels_dir.glob("*.*") if f.suffix.lower() in [".png", ".jpg", ".tif"]])

        for mask_path in tqdm(label_files, desc=f"Converting {split}", ncols=100):
            total_files += 1
            output_path = yolo_dir / f"{mask_path.stem}.txt"

            try:
                poly_count, class_count = convert_mask_to_yolo(mask_path, output_path)
                total_converted += 1
            except Exception as e:
                logger.error(f"Failed on {mask_path.name}: {e}")

        logger.info(f"{split} done: {total_converted}/{total_files} masks converted.")

    logger.info("\nAll splits processed.")
    logger.info(f"Total masks converted: {total_converted}/{total_files}")


# Entry Point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert segmentation masks to YOLO format with remapping.")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to dataset root (e.g., ../data/aerial_dataset)")
    args = parser.parse_args()

    main(args.dataset_path)
