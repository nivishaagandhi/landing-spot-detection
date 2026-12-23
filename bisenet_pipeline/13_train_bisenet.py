#!/usr/bin/env python3
"""
13_train_bisenet.py
--------------------
BiSeNetV2 Training Script for UAV Landing Zone Detection

Trains a BiSeNetV2 model to segment surface types in aerial UAV imagery.

- Loads UAV images and the masks from 12_remap_labels.py.
- Handles BiSeNetV2's multi-output supervision during training.
- Supports pretrained weight loading and YAML-based configuration.
- Saves the trained model checkpoint after training.

Author: Nivisha Gandhi
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# Path Setup / Import BiSeNet model
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "bisenet_config.yaml"
BISENET_MODELS_DIR = ROOT_DIR / "BiSeNet" / "lib" / "models"
sys.path.append(str(BISENET_MODELS_DIR))

try:
    from bisenetv2 import BiSeNetV2
except ModuleNotFoundError as e:
    sys.exit(f"Could not import BiSeNetV2 ({e}). Run: git submodule update --init")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# Config Loader
def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"Loaded config: {cfg}")
    return cfg


# Dataset
class UAVDataset(Dataset):
    """Image and mask pairs matched by filename. Masks hold class IDs 0-8."""

    def __init__(self, image_dir, mask_dir, size=(512, 512)):
        for folder in (image_dir, mask_dir):
            if not folder.is_dir():
                sys.exit(f"Folder not found: {folder}. Run scripts 11 and 12 first.")

        masks = {p.stem: p for p in mask_dir.glob("*.png")}
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.pairs = [(img, masks[img.stem]) for img in images if img.stem in masks]
        if not self.pairs:
            sys.exit(f"No image-mask pairs found in {image_dir} and {mask_dir}")

        self.size = size  # (width, height)
        self.to_tensor = transforms.ToTensor()
        print(f"Found {len(self.pairs)} image-mask pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB").resize(self.size, Image.BILINEAR)
        # Nearest keeps class IDs intact, other filters would mix them
        mask = Image.open(mask_path).resize(self.size, Image.NEAREST)
        return self.to_tensor(image), torch.from_numpy(np.array(mask)).long()


# Pretrained Weights
def load_pretrained(model, path, device):
    """
    Load every pretrained layer that fits the model.

    The Cityscapes weights have 19 classes, so the final layers do not fit and are
    trained from scratch.
    """
    state_dict = torch.load(path, map_location=device)
    own = model.state_dict()
    fitting = {k: v for k, v in state_dict.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(fitting, strict=False)
    print(f"Loaded {len(fitting)} of {len(own)} layers from {path}")


# Train Function
def train(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    progress = tqdm(loader, desc="Training", leave=False)

    for images, masks in progress:
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)  # BiSeNetV2 outputs multiple feature maps (main + auxiliary)

        # Handle tuple outputs from BiSeNet
        if isinstance(outputs, (tuple, list)):
            main_out, *aux_outs = outputs
            # Compute loss and backpropagate
            loss = criterion(main_out, masks)
            for aux in aux_outs:
                loss += 0.4 * criterion(aux, masks)
        else:
            loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        progress.set_postfix(loss=loss.item())

    avg_loss = running_loss / len(loader)
    return avg_loss


# Main Training Loop
def main():
    cfg = load_config(CONFIG_PATH)

    # Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    dataset = UAVDataset(
        ROOT_DIR / cfg["train_images"],
        ROOT_DIR / cfg["train_masks"],
        size=(cfg["input_width"], cfg["input_height"]),
    )
    # A last batch with a single image would fail in batch normalization
    single_left = len(dataset) > cfg["batch_size"] and len(dataset) % cfg["batch_size"] == 1
    dataloader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=single_left)

    # Model Initialization
    model = BiSeNetV2(cfg["num_classes"]).to(device)

    # Load pretrained weights
    pretrained = ROOT_DIR / cfg["pretrained_weights"] if cfg.get("pretrained_weights") else None
    if pretrained and pretrained.exists():
        load_pretrained(model, pretrained, device)
    else:
        print("No Cityscapes weights found, using the default BiSeNetV2 initialization.")

    # Loss and Optimizer Setup
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    # Training Loop
    print("Starting training loop...")
    for epoch in range(cfg["epochs"]):
        loss = train(model, dataloader, optimizer, criterion, device)
        print(f"Epoch [{epoch+1}/{cfg['epochs']}], Loss: {loss:.4f}")

    # Save model checkpoint
    save_path = ROOT_DIR / cfg["save_path"]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")


# Entry Point
if __name__ == "__main__":
    main()
