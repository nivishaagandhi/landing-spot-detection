"""
configs/cmap.py
---------------
Cleaned color map for aerial segmentation -> YOLO conversion.
Keeps only 0–8 valid classes, defines RGB codes, and provides
a helper mapping for unknown class colors to their closest match.
"""

import numpy as np
from scipy.spatial import distance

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


# --- Optional: define known remap hints for unlisted classes ---
# These are RGBs from your original cmap (classes 9–25), mapped to nearest valid ones.
unknown_to_known = {
    9: 7,   # container → container (same class)
    10: 3,  # airstrip → paved_motor_road
    11: 2,  # traffic_barrier → dirt_motor_road
    12: 6,  # unknown gray → bridge
    13: 8,  # green_field → green_field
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


# --- Debug info ---
if __name__ == "__main__":
    print("✅ Valid YOLO classes:")
    for k, v in cmap.items():
        print(f"  {k}: {v['name']} -> {v['RGB']}")

    print("\n🔁 Remap rules for unknown classes:")
    for k, v in unknown_to_known.items():
        print(f"  {k} → {v} ({cmap[v]['name']})")
