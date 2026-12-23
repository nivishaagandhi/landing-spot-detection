#!/usr/bin/env python3
"""
10_visualize_yolo_labels.py
---------------------------
Draws YOLO segmentation polygons or boxes on the images.
Saves the overlays for quick inspection.

Usage:
python3 10_visualize_yolo_labels.py \
    --labels ../data/aerial_dataset/test/labels \
    --images ../data/aerial_dataset/test/images \
    --output ../outputs/yolo_test_visualizations

Author: Nivisha Gandhi
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0),
    (0, 255, 255), (255, 0, 255), (255, 255, 0),
    (128, 0, 128), (128, 128, 0), (0, 128, 128)
]


# Helpers
def yolo_to_points(line, img_w, img_h):
    """
    Convert one YOLO label line to (class ID, pixel corner points).

    A line with 4 values after the class ID is a box (x_center, y_center, width, height).
    A line with 6 or more is a polygon (x1, y1, x2, y2, ...). All values are normalized.
    """
    parts = line.split()
    values = [float(v) for v in parts[1:]]

    if len(values) == 4:
        x_c, y_c, w, h = values
        points = [(x_c - w / 2, y_c - h / 2), (x_c + w / 2, y_c - h / 2),
                  (x_c + w / 2, y_c + h / 2), (x_c - w / 2, y_c + h / 2)]
    elif len(values) >= 6 and len(values) % 2 == 0:
        points = list(zip(values[::2], values[1::2]))
    else:
        return None

    pixels = np.array(points) * [img_w, img_h]
    return int(parts[0]), pixels.round().astype(np.int32)


def draw_labels(img, lines):
    """Draw every valid label line on the image."""
    h, w = img.shape[:2]
    for line in lines:
        label = yolo_to_points(line, w, h)
        if label is None:
            continue
        cls, points = label
        color = COLORS[cls % len(COLORS)]
        cv2.polylines(img, [points], True, color, 2)
        x, y = points.min(axis=0)
        cv2.putText(img, str(cls), (int(x), max(20, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


# Main
def main():
    parser = argparse.ArgumentParser(description="Draw YOLO labels on images.")
    parser.add_argument("--labels", required=True, help="Path to YOLO label folder (.txt)")
    parser.add_argument("--images", required=True, help="Path to corresponding images")
    parser.add_argument("--output", required=True, help="Path to save visualizations")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    images = {p.stem: p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}

    saved = 0
    for label_path in sorted(Path(args.labels).glob("*.txt")):
        img_path = images.get(label_path.stem)
        if img_path is None:
            print(f"[WARN] Image not found for label: {label_path.name}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] Could not read image: {img_path.name}")
            continue

        draw_labels(img, label_path.read_text(encoding="utf-8").splitlines())
        cv2.imwrite(os.path.join(args.output, img_path.name), img)
        saved += 1

    print(f"{saved} visualizations saved to {args.output}")


if __name__ == "__main__":
    main()
