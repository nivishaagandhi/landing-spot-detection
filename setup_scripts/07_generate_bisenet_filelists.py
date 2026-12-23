#!/usr/bin/env python3
"""
07_generate_bisenet_filelists.py

Purpose:
    Automatically generate train/val/test file lists for BiSeNetV2 segmentation training.
    Each line in the output text files contains:
        <relative_image_path> <relative_mask_path>
    Example:
        data/aerial_dataset/train/images/1669702597.499845982.jpg data/aerial_dataset/train/labels/1669702597.499845982.png

Features:
    - Works recursively for any number of images and folders
    - Handles multiple splits: train, val, test
    - Creates a dedicated folder for 'bisenet_filelists' inside `aerial_dataset/`
    - Produces relative paths
    - Only includes images with existing corresponding label IDs

Note:
    The lists point to the original UAVScenes label IDs (0-25) and are meant for the
    training tools of the BiSeNet project. 13_train_bisenet.py does not use them.

Author: Nivisha Gandhi
"""

import os

# Configuration

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "aerial_dataset")

# Splits to process
SPLITS = ["train", "val", "test"]

# Image and label subfolders
IMAGES_SUBFOLDER = "images"
LABELS_SUBFOLDER = "labels"

# File extensions
IMAGE_EXTENSIONS = [".jpg", ".png"]
LABEL_EXTENSION = ".png"

# Folder to store BiSeNet file lists
FILELIST_FOLDER_NAME = "bisenet_filelists"
FILELIST_FOLDER = os.path.join(DATA_ROOT, FILELIST_FOLDER_NAME)

# Helper Function
def generate_file_list(split):
    """
    Generates a BiSeNet-compatible file list for a given split and saves it
    to the bisenet_filelists folder.
    """
    images_dir = os.path.join(DATA_ROOT, split, IMAGES_SUBFOLDER)
    labels_dir = os.path.join(DATA_ROOT, split, LABELS_SUBFOLDER)
    output_txt = os.path.join(FILELIST_FOLDER, f"{split}.txt")

    # Check directories exist
    if not os.path.isdir(images_dir):
        print(f"Warning: Images directory not found for split '{split}': {images_dir}")
        return
    if not os.path.isdir(labels_dir):
        print(f"Warning: Labels directory not found for split '{split}': {labels_dir}")
        return

    # Recursively collect image files
    image_files = []
    for root, _, files in os.walk(images_dir):
        for file in files:
            if os.path.splitext(file)[1].lower() in IMAGE_EXTENSIONS:
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, start=PROJECT_ROOT)
                image_files.append(rel_path)

    image_files.sort()

    # Write file list
    valid_count = 0
    with open(output_txt, "w") as f:
        for img_path in image_files:
            filename = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(labels_dir, filename + LABEL_EXTENSION)

            if os.path.isfile(label_path):
                rel_label = os.path.relpath(label_path, start=PROJECT_ROOT)
                f.write(f"{img_path} {rel_label}\n")
                valid_count += 1
            else:
                print(f"Warning: Label not found for image: {img_path}")

    print(f"[{split}] {valid_count} valid image-mask pairs written to {output_txt}")


# Main
if __name__ == "__main__":
    os.makedirs(FILELIST_FOLDER, exist_ok=True)
    for split in SPLITS:
        generate_file_list(split)

    print(f"All file lists generated in folder: {FILELIST_FOLDER}")
    print("Done!")
