# Aerial Surface Segmentation Pipeline

This repository provides a **modular and reproducible pipeline** for preparing, training, and evaluating **aerial imagery segmentation models**, specifically **YOLOv8** and **BiSeNetV2**, to detect and classify safe landing areas from UAV imagery.

The workflow is designed to be **idempotent**, **dataset-agnostic**, and **GPU-compatible**, with clear stage separation across setup, YOLO training, and BiSeNet segmentation.

---

# Repository Overview


---

## Workflow Summary

The pipeline is executed in **Four Major Stages**:

### **1️⃣ Setup Phase – Dataset Preparation**

Navigate to the `setup_scripts/` folder and run sequentially:

| Script | Purpose |
|--------|----------|
| **01_prepare_dataset.py** | Recursively extracts all `.zip` archives in `data/`, creates the canonical dataset layout under `data/aerial_dataset/`, and safely deletes zips post extraction. Idempotent and robust. |
| **02_split_dataset.py** | Splits dataset into `train/val/test` ensuring only valid image–mask pairs, prefixing filenames to avoid collisions, and creating symlinks for clean structure. |
| **03_create_class_mapping.py** | Scans masks to extract unique class IDs, computes image dimension stats, and outputs `classes.json`. |
| **04_generate_yolo_config.py** | Generates YOLOv8-compatible `data.yaml` using the class mapping from the previous step. |
| **05_verify_dataset_integrity.py** | Ensures 1:1 correspondence between images and labels for all splits and reports mismatches. |

> **Output:**  
> `data/aerial_dataset/{train,val,test}/{images,labels}`  
> `classes.json`, `data.yaml`

---

### **2️⃣ YOLO Phase – Segmentation Training & Evaluation**

Once the dataset is prepared, navigate to the `yolo/` folder.

| Script | Purpose |
|--------|----------|
| **06_verify_dataset_structure.py** | Verifies dataset folder layout, readability, and image-label pairing before YOLO training. |
| **07_convert_masks_to_yolo_remap.py** | Converts segmentation masks to YOLOv8 segmentation format (.txt files) using color remapping from `configs/cmap.py`. |
| **08_train_yolo.py** | Trains a YOLOv8 segmentation model. Loads weights and parameters from YAML config, auto-detects GPU/CPU, and saves checkpoints. |
| **09_evaluate_yolo_results.py** | Evaluates a trained YOLOv8 model on validation or test sets and reports metrics such as mAP and IoU. |
| **10_visualize_yolo_labels.py** | Overlays YOLO segmentation or box labels on images for visual inspection of annotations. |

> **Output:**  
> - Trained YOLO model weights  
> - Evaluation metrics and visualization images (saved under `outputs/`)  

---

### **3️⃣ BiSeNet Phase – Secondary Segmentation Model**

After YOLO, the BiSeNet pipeline can be run from `bisenet_pipeline/`.

| Script | Purpose |
|--------|----------|
| **11_prepare_dataset.py** | Creates BiSeNet-specific symbolic links for train/val/test datasets under `bisenet_dataset/`. |
| **12_remap_labels.py** | Remaps label IDs and colors into BiSeNetV2-compatible class IDs (0–8), overwriting masks safely. |
| **13_train_bisenet.py** | Trains BiSeNetV2 for safe landing segmentation using preprocessed data. Supports pretrained weights and YAML-based configs. |
| **14_evaluate_bisenet.py** | *(Work in progress)* – Will evaluate BiSeNet performance on validation/test splits. |

> **Output:**  
> - BiSeNet-trained model weights  
> - Prepared dataset under `bisenet_dataset/`

---
### **4️⃣ Fusion Phase – YOLO + BiSeNet Integration**

After both **YOLOv8** and **BiSeNetV2** have been trained individually, the next step is to **fuse them into a hybrid inference pipeline**.  
This stage combines **object detection (YOLO)** and **semantic segmentation (BiSeNet)** for robust aerial surface and object analysis.

**Concept Overview**
- The system continuously runs **YOLO** for real-time object detection on aerial imagery.  
- Every **3 minutes**, **BiSeNet** is triggered to re-segment the scene and validate or refine YOLO detections.  
- If **YOLO detects no objects**, **BiSeNet** automatically runs to confirm the absence of relevant surfaces or to catch missed regions.  

**Pipeline Logic (Simplified)**
1. Run YOLO inference loop on incoming aerial frames.  
2. Every `T = 3 minutes`, invoke BiSeNet on the latest frames for dense surface segmentation.  
3. If `YOLO_detections == 0`, immediately trigger BiSeNet for scene validation.  
4. Fuse both outputs (YOLO bounding boxes + BiSeNet segmentation masks) for downstream analysis or decision-making.  

**Benefits**
- High recall and reliability through cross-model validation  
- Efficient GPU utilization (YOLO for speed, BiSeNet for precision)  
- Modular and scheduler-friendly design for integration into real-time UAV pipelines  

> *Future work:* Automate this fusion loop using a lightweight scheduler, multiprocessing script, or ROS node to manage both inference pipelines.

---

##  Dataset Layout (Canonical)


---

## Requirements

- Python 3.9+
- PyTorch (with CUDA if available)
- Ultralytics YOLOv8
- OpenCV, NumPy, Pillow
- tqdm, PyYAML, json, pathlib

Install dependencies:
```bash
pip install -r requirements.txt


# 1️⃣ Setup the dataset
cd setup_scripts
python3 01_prepare_dataset.py
python3 02_split_dataset.py
python3 03_create_class_mapping.py
python3 04_generate_yolo_config.py
python3 05_verify_dataset_integrity.py

# 2️⃣ Train YOLO
cd ../yolo
python3 06_verify_dataset_structure.py
python3 07_convert_masks_to_yolo_remap.py
python3 08_train_yolo.py

# 3️⃣ Train BiSeNet
cd ../bisenet_pipeline
python3 11_prepare_dataset.py
python3 12_remap_labels.py
python3 13_train_bisenet.py
