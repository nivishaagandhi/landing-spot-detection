#!/usr/bin/env python3
"""
13_train_bisenet.py
--------------------
BiSeNetV2 Training Script for UAV Landing Zone Detection

Trains a BiSeNetV2 model to segment safe landing areas from aerial UAV imagery.

- Loads and preprocesses UAV images and masks (resized, remapped, tensorized).  
- Handles BiSeNetV2’s multi output supervision during training.  
- Supports pretrained weight loading and YAML based configuration.  
- Saves the trained model checkpoint after each training run.


Author: Nivishaa Gandhi

"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# Path Setup / Import BiSeNet model
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIGS_DIR = os.path.join(ROOT_DIR, "configs")
BISE_MODELS_DIR = os.path.join(ROOT_DIR, "BiSeNet", "lib", "models")

sys.path.append(ROOT_DIR)
sys.path.append(CONFIGS_DIR)
sys.path.append(BISE_MODELS_DIR)

print(f"Added paths:\n  ROOT_DIR: {ROOT_DIR}\n  CONFIGS_DIR: {CONFIGS_DIR}\n  BISE_MODELS_DIR: {BISE_MODELS_DIR}")

# Imports
try:
    from cmap_bisenet import rgb_to_class
    print("Successfully imported rgb_to_class from cmap_bisenet.")
except Exception as e:
    print(f"Could not import cmap_bisenet: {e}")

try:
    from bisenetv2 import BiSeNetV2
    print("Successfully imported BiSeNetV2.")
except Exception as e:
    print(f"Could not import BiSeNetV2: {e}")


# Config Loader
def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"Loaded config: {cfg}")
    return cfg


# Dataset
class UAVDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, size=(512, 512)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))
        self.transform = transform
        self.size = size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        # Resize both
        image = image.resize(self.size, Image.BILINEAR)
        mask = mask.resize(self.size, Image.NEAREST)

        mask = rgb_to_class(np.array(mask))

        if self.transform:
            image = self.transform(image)

        mask = torch.tensor(mask, dtype=torch.long)
        return image, mask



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
    cfg_path = os.path.join(CONFIGS_DIR, "bisenet_config.yaml")
    cfg = load_config(cfg_path)

    # Device Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Transformations
    transform = transforms.Compose([
        transforms.Resize((cfg["input_height"], cfg["input_width"])),
        transforms.ToTensor(),
    ])

    dataset = UAVDataset(cfg["train_images"], cfg["train_masks"], transform)
    dataloader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    # Model Initialization
    model = BiSeNetV2(cfg["num_classes"])
    model = model.to(device)

    # Load pretrained weights
    if cfg.get("pretrained_weights") and os.path.exists(cfg["pretrained_weights"]):
        try:
            print(f"Loading pretrained weights from {cfg['pretrained_weights']}")
            state_dict = torch.load(cfg["pretrained_weights"], map_location=device)
            model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Could not load pretrained weights: {e}")
    else:
        print("No pretrained weights found, starting from scratch.")

    # Loss and Optimizer Setup
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"])

    # Training Loop
    print("Starting training loop...")
    for epoch in range(cfg["epochs"]):
        loss = train(model, dataloader, optimizer, criterion, device)
        print(f"Epoch [{epoch+1}/{cfg['epochs']}], Loss: {loss:.4f}")

    # Save model checkpoint
    os.makedirs(os.path.dirname(cfg["save_path"]), exist_ok=True)
    torch.save(model.state_dict(), cfg["save_path"])
    print(f"Model saved to {cfg['save_path']}")


# Entry Point
if __name__ == "__main__":
    import numpy as np
    main()
