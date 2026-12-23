#!/usr/bin/env python3
"""
06_verify_dataset_structure.py
------------------------------
Description:
    This script verifies the dataset integrity and structure before training YOLO.
    It checks:
        - Existence of train/val/test folders
        - Proper subfolders (images, labels)
        - Matching image-label pairs (.png label masks, so run setup script 06 first)
        - Image/mask readability
        - File count summaries

Usage:
    python3 06_verify_dataset_structure.py --dataset_path ../data/aerial_dataset

Author: Nivisha Gandhi
"""

import cv2
import argparse
import logging
from pathlib import Path
from tqdm import tqdm


# Utility Functions

def setup_logger():
    """Configure logging for console output and file log"""
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "verify_dataset_structure.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, mode="w"),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def check_subfolders(base_path: Path):
    """Ensure train, val, test directories exist and contain subfolders."""
    expected_splits = ["train", "val", "test"]
    missing = []

    for split in expected_splits:
        split_path = base_path / split
        if not split_path.exists():
            missing.append(split)
            continue

        for subdir in ["images", "labels"]:
            if not (split_path / subdir).exists():
                logging.warning(f"Missing subfolder: {split_path / subdir}")

    if missing:
        raise FileNotFoundError(f"Missing dataset splits: {', '.join(missing)}")

    logging.info(f"Verified splits and subfolders: {expected_splits}")


def get_file_pairs(images_dir: Path, labels_dir: Path):
    """Get valid image-label filename pairs based on base names"""
    image_files = sorted([f for f in images_dir.glob("*.*") if f.suffix.lower() in [".png", ".jpg", ".jpeg"]])
    label_files = sorted([f for f in labels_dir.glob("*.*") if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".tif"]])

    image_basenames = {f.stem for f in image_files}
    label_basenames = {f.stem for f in label_files}

    common = image_basenames & label_basenames
    missing_labels = image_basenames - label_basenames
    missing_images = label_basenames - image_basenames

    return sorted(common), list(missing_labels), list(missing_images)


def check_readability(pairs, images_dir: Path, labels_dir: Path, sample_limit=50):
    """Ensure that sample images and labels can be opened with OpenCV."""
    failed_images, failed_labels = [], []
    sample_pairs = pairs[:sample_limit]

    # Images are .jpg in UAVScenes, so look files up by name instead of assuming .png
    images = {f.stem: f for f in images_dir.iterdir() if f.suffix.lower() in [".png", ".jpg", ".jpeg"]}

    for basename in tqdm(sample_pairs, desc="Checking file readability", ncols=100):
        img_path = images[basename]
        lbl_path = labels_dir / f"{basename}.png"

        img = cv2.imread(str(img_path))
        lbl = cv2.imread(str(lbl_path), cv2.IMREAD_UNCHANGED)

        if img is None:
            failed_images.append(str(img_path))
        if lbl is None:
            failed_labels.append(str(lbl_path))

    if failed_images:
        logging.error(f"Unreadable images: {len(failed_images)} files")
    if failed_labels:
        logging.error(f"Unreadable labels: {len(failed_labels)} files")

    return failed_images, failed_labels


def summarize_dataset(split: str, pairs, missing_labels, missing_images):
    """Print dataset summary statistics for a split."""
    logging.info(f"\nSplit: {split}")
    logging.info(f"Total matched pairs: {len(pairs)}")
    logging.info(f"Missing labels: {len(missing_labels)}")
    logging.info(f"Missing images: {len(missing_images)}")


# Main
def main(dataset_path: str):
    logger = setup_logger()
    base_path = Path(dataset_path)

    logger.info(f"Verifying dataset at: {base_path.resolve()}")
    check_subfolders(base_path)

    overall_stats = {}

    for split in ["train", "val", "test"]:
        split_path = base_path / split
        images_dir = split_path / "images"
        labels_dir = split_path / "labels"

        pairs, missing_labels, missing_images = get_file_pairs(images_dir, labels_dir)
        summarize_dataset(split, pairs, missing_labels, missing_images)

        failed_images, failed_labels = check_readability(pairs, images_dir, labels_dir)
        overall_stats[split] = {
            "pairs": len(pairs),
            "missing_labels": len(missing_labels),
            "missing_images": len(missing_images),
            "failed_images": len(failed_images),
            "failed_labels": len(failed_labels)
        }

    logger.info("\nDataset verification completed.")
    logger.info("Summary:")
    for split, stats in overall_stats.items():
        logger.info(f"[{split}] {stats}")


# Entry Point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify YOLO dataset structure and integrity.")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to dataset root (e.g., ../data/aerial_dataset)")
    args = parser.parse_args()

    main(args.dataset_path)
