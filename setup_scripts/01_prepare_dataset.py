#!/usr/bin/env python3
"""
01_prepare_dataset.py
----------------------
- Recursively find and extract all .zip archives under the `data/` folder.
  Extraction is performed in-place: each zip is unpacked to a folder with the zip's
  stem (filename without .zip) inside the same parent directory, and the zip file is
  removed after successful extraction.
- Create the canonical dataset layout used by the downstream scripts:
    data/aerial_dataset/
        train/images, train/labels
        val/images,   val/labels
        test/images,  test/labels

Notes / design choices:
- Use pathlib and resolve paths relative to project root (robust for AnyDesk runs).
- Extraction deletes the original .zip only after a successful extract.
- Idempotent: re-running will skip already extracted archives and won't clobber directories.

Author: Nivishaa Gandhi
"""

import zipfile
from pathlib import Path
import sys
import traceback

# Resolve project root robustly 
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_ROOT = PROJECT_ROOT / "data"
AERIAL_DATASET = DATA_ROOT / "aerial_dataset"

def unzip_recursive(root: Path):
    """
    Recursively extract all .zip files found under `root` (in-place).
    Each archive <parent>/<name>.zip is extracted to <parent>/<name> and then the .zip is removed.
    """
    zips = list(root.rglob("*.zip"))
    if not zips:
        print("No .zip files found under", root)
        return

    print(f"Found {len(zips)} .zip files — extracting (in-place).")
    for z in zips:
        try:
            dest = z.parent / z.stem
            if dest.exists():
                print(f"Already extracted: {z} -> {dest}")
                # optionally contents could also be verified here
                # z.unlink()  # remove zip to save space 
                continue

            print(f"Extracting {z} -> {dest} ...")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(dest)
            # If control reaches here, extraction succeeded. Removing the zip to free space
            # z.unlink()
            # print(f"Extracted and removed archive: {z.name}")
        except Exception as e:
            print(f"Failed to extract {z}: {e}")
            traceback.print_exc()

def build_dataset_structure(aerial_dir: Path):
    """Create canonical train/val/test images + color_labels folders."""
    for split in ("train", "val", "test"):
        (aerial_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (aerial_dir / split / "color_labels").mkdir(parents=True, exist_ok=True)
    print(f"Created dataset folders at {aerial_dir.resolve()}")

def main():
    print(f"Project root: {PROJECT_ROOT}")
    print("Step 1 — Unzip archives (if any).")
    unzip_recursive(DATA_ROOT)

    print("\nStep 2 — Ensure aerial_dataset layout exists.")
    build_dataset_structure(AERIAL_DATASET)

    print("\n01_prepare_dataset.py complete. Run 02_split_dataset.py next.")

if __name__ == "__main__":
    main()
