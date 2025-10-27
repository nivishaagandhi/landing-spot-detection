#!/usr/bin/env python3
"""
10_visualize_yolo_labels.py
---------------------------
Visualize YOLO segmentation/box labels on images.
Saves overlayed images for quick inspection.

Usage:
python3 10_visualize_yolo_labels.py \
    --labels ../data/aerial_dataset/test/labels \
    --images ../data/aerial_dataset/test/images \
    --output ../outputs/yolo_test_visualizations

Author: Nivishaa Gandhi
"""


import os
import cv2
import argparse
import numpy as np

# Args
parser = argparse.ArgumentParser()
parser.add_argument("--labels", required=True, help="Path to YOLO label folder (.txt)")
parser.add_argument("--images", required=True, help="Path to corresponding images")
parser.add_argument("--output", required=True, help="Path to save visualizations")
parser.add_argument("--img_size", type=int, default=768)
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

# Helpers
def yolo_to_bbox(line, img_w, img_h):
    """Convert YOLO bbox line to pixel coordinates."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls, x_c, y_c, w, h = map(float, parts[:5])
    x1 = int((x_c - w / 2) * img_w)
    y1 = int((y_c - h / 2) * img_h)
    x2 = int((x_c + w / 2) * img_w)
    y2 = int((y_c + h / 2) * img_h)
    return int(cls), x1, y1, x2, y2

COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0),
    (0, 255, 255), (255, 0, 255), (255, 255, 0),
    (128, 0, 128), (128, 128, 0), (0, 128, 128)
]

# Main Loop
for lbl_file in sorted(os.listdir(args.labels)):
    if not lbl_file.endswith(".txt"):
        continue

    label_path = os.path.join(args.labels, lbl_file)
    img_file = lbl_file.replace(".txt", ".png")
    img_path = os.path.join(args.images, img_file)

    if not os.path.exists(img_path):
        print(f"[WARN] Image not found for label: {lbl_file}")
        continue

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        print(f"[SKIP] Corrupt or non-text label file: {lbl_file}")
        continue

    img = cv2.imread(img_path)
    if img is None:
        print(f"[SKIP] Could not read image: {img_file}")
        continue

    h, w = img.shape[:2]
    for line in lines:
        bbox = yolo_to_bbox(line, w, h)
        if not bbox:
            continue
        cls, x1, y1, x2, y2 = bbox
        color = COLORS[cls % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, str(cls), (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    save_path = os.path.join(args.output, img_file)
    cv2.imwrite(save_path, img)

print(f"Visualizations saved to {args.output}")
