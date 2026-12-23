"""
configs/cmap.py
---------------
Class definitions shared by the YOLO and BiSeNet pipelines.

UAVScenes uses label IDs from 0 to 25. This project trains on 9 classes (0-8).
This module holds the names and colors of those 9 classes, the rules for merging
the other UAVScenes IDs into them, and helpers that apply the rules to whole masks.

Author: Nivisha Gandhi
"""

import numpy as np

# Only the 9 valid classes (0–8) used in training
cmap = {
    0: {'name': 'background', 'RGB': [0, 0, 0]},
    1: {'name': 'roof', 'RGB': [119, 11, 32]},
    2: {'name': 'dirt_motor_road', 'RGB': [180, 165, 180]},
    3: {'name': 'paved_motor_road', 'RGB': [128, 64, 128]},
    4: {'name': 'river', 'RGB': [173, 216, 230]},
    5: {'name': 'pool', 'RGB': [0, 80, 100]},
    6: {'name': 'bridge', 'RGB': [150, 100, 100]},
    7: {'name': 'container', 'RGB': [250, 170, 30]},
    8: {'name': 'green_field', 'RGB': [107, 142, 35]},
}

# Precompute lookups
id2rgb = np.array([v['RGB'] for v in cmap.values()])
rgb2id = {tuple(v['RGB']): k for k, v in cmap.items()}


# --- Fallback function ---
def find_closest_class(rgb):
    """Return closest valid class ID for a given RGB."""
    rgb = np.array(rgb)
    dists = np.linalg.norm(id2rgb - rgb, axis=1)
    return int(np.argmin(dists))


# --- Merge rules for the UAVScenes IDs outside 0-8 ---
# Keys are original UAVScenes label IDs, values are training class IDs.
unknown_to_known = {
    9: 7,   # container → container (same class, new ID)
    10: 3,  # airstrip → paved_motor_road
    11: 2,  # traffic_barrier → dirt_motor_road
    12: 6,  # unknown gray → bridge
    13: 8,  # green_field → green_field (same class, new ID)
    14: 8,  # wild_field → green_field
    15: 1,  # solar_board → roof
    16: 1,  # umbrella → roof (visual similarity)
    17: 1,  # transparent_roof → roof
    18: 7,  # car_park → container
    19: 3,  # paved_walk → paved_motor_road
    20: 7,  # sedan → container
    21: 2,  # gray object → dirt_motor_road
    22: 1,  # reddish unknown → roof
    23: 1,  # magenta unknown → roof
    24: 7,  # truck → container
    25: 3,  # bluish unknown → paved_motor_road
}


# --- Helper for remapping ---
def remap_class_id(class_id, rgb=None):
    """Safely remap invalid class IDs to the nearest valid one."""
    if class_id in cmap:
        return class_id
    if class_id in unknown_to_known:
        return unknown_to_known[class_id]
    if rgb is not None:
        return find_closest_class(rgb)
    return 0  # fallback to background


# --- Whole-mask helpers ---
def ids_to_training_ids(mask):
    """
    Convert an HxW mask of UAVScenes label IDs (0-25) to training IDs (0-8).

    A lookup table replaces a per-pixel loop. IDs without a rule become background.
    """
    lookup = np.array([remap_class_id(i) for i in range(256)], dtype=np.uint8)
    return lookup[mask]


def rgb_to_class(mask_rgb):
    """
    Convert an HxWx3 RGB mask to training IDs (0-8).

    Colors in `cmap` map exactly. Any other color takes the class with the closest color.
    """
    flat = mask_rgb.reshape(-1, 3).astype(np.uint32)
    # Pack each color into one integer so that finding unique colors stays fast
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    colors, inverse = np.unique(packed, return_inverse=True)

    classes = np.empty(len(colors), dtype=np.uint8)
    for i, color in enumerate(colors.tolist()):
        rgb = (color >> 16, (color >> 8) & 255, color & 255)
        classes[i] = rgb2id[rgb] if rgb in rgb2id else find_closest_class(rgb)

    return classes[inverse].reshape(mask_rgb.shape[:2])


# --- Debug info ---
if __name__ == "__main__":
    print("Training classes:")
    for k, v in cmap.items():
        print(f"  {k}: {v['name']} -> {v['RGB']}")

    print("\nMerge rules for other UAVScenes IDs:")
    for k, v in unknown_to_known.items():
        print(f"  {k} → {v} ({cmap[v]['name']})")
