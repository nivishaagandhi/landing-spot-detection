#!/usr/bin/env python3
"""
03_generate_yolo_labels.py

UAVScenes --> YOLOv8-Seg label converter

Reads:  data/aerial_dataset/<split>/color_labels/*.png
Writes: data/aerial_dataset/<split>/labels/*.txt

Only the exact colors in configs/cmap.py are used. All other colors count as background.

Features:
- (Vectorised) CPU preprocessing
- Polygon simplification
- Multiprocessing
- YOLOv8-seg labels

Author: Nivisha Gandhi
"""

import os
import sys
import cv2
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial


# Path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from configs.cmap import rgb2id

# Config
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "aerial_dataset")
SPLITS = ["train", "val", "test"]

MIN_AREA = 100      # ignore tiny polygons
SIMPLIFY_EPS = 2.0  # contour simplification
NUM_PROCESSES = max(1, cpu_count() - 1)

# Vectorized mask --> class map
def mask_to_class_map(mask):
    """
    Fast conversion of HxWx3 mask to HxW class map using vectorization
    """
    h, w, _ = mask.shape
    flat_mask = mask.reshape(-1, 3)
    class_map_flat = np.zeros((h * w,), dtype=np.uint8)

    for rgb, cid in rgb2id.items():
        rgb_arr = np.array(rgb, dtype=np.uint8)
        matches = np.all(flat_mask == rgb_arr, axis=1)
        class_map_flat[matches] = cid

    return class_map_flat.reshape(h, w)

# Polygon extraction
def extract_polygons(class_map, class_id):
    binary = (class_map == class_id).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        approx = cv2.approxPolyDP(c, SIMPLIFY_EPS, True)
        if approx.shape[0] >= 3:
            polygons.append(approx.squeeze())
    return polygons

def normalize_polygon(poly, w, h):
    return [x / w if i % 2 == 0 else x / h for i, x in enumerate(np.ravel(poly))]

# Single image processing
def process_image(img_name, split):
    img_dir = os.path.join(DATA_ROOT, split, "images")
    mask_dir = os.path.join(DATA_ROOT, split, "color_labels")
    label_dir = os.path.join(DATA_ROOT, split, "labels")
    os.makedirs(label_dir, exist_ok=True)

    mask_path = os.path.join(mask_dir, img_name.rsplit(".",1)[0] + ".png")
    if not os.path.exists(mask_path):
        return 0  # skip missing mask

    mask = cv2.imread(mask_path)
    if mask is None:
        return 0

    # convert BGR --> RGB for correct color mapping
    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

    h, w, _ = mask.shape
    class_map = mask_to_class_map(mask)

    label_lines = []
    for class_id in np.unique(class_map):
        if class_id == 0:  # skip background
            continue
        polygons = extract_polygons(class_map, class_id)
        for poly in polygons:
            norm_poly = normalize_polygon(poly, w, h)
            line = " ".join([str(class_id)] + [f"{p:.6f}" for p in norm_poly])
            label_lines.append(line)

    label_path = os.path.join(label_dir, img_name.rsplit(".",1)[0] + ".txt")
    with open(label_path, "w") as f:
        f.write("\n".join(label_lines))
    return 1

# Process a full split
def process_split(split):
    print(f"\nProcessing split: {split}")
    img_dir = os.path.join(DATA_ROOT, split, "images")
    img_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg",".png"))])

    with Pool(NUM_PROCESSES) as pool:
        results = list(tqdm(pool.imap_unordered(partial(process_image, split=split), img_files),
                            total=len(img_files), desc=split, unit="img"))

    print(f"{split} done | {sum(results)}/{len(img_files)} labels created")

# Entry point
if __name__ == "__main__":
    print("Creating YOLOv8-Seg labels (fast CPU)")
    print("Project root:", PROJECT_ROOT)
    print("Dataset root:", DATA_ROOT)
    print("Using CPU cores:", NUM_PROCESSES)

    for split in SPLITS:
        process_split(split)

    print("\nYOLOv8-Seg dataset ready!")
