import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from collections import Counter
import numpy as np

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

class FERDataset(Dataset):
    """Memory-efficient lazy-loading PyTorch Dataset for Facial Expression Recognition."""
    def __init__(self, manifest_path, transform=None):
        self.samples = []
        self.transform = transform
        
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
            
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    img_path, class_name = parts[0], parts[1]
                    if class_name in CLASS_TO_IDX:
                        self.samples.append((img_path, CLASS_TO_IDX[class_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            with Image.open(img_path) as img:
                img = img.convert("L")  # 1-channel grayscale 48x48
                if self.transform:
                    img = self.transform(img)
                return img, label
        except Exception:
            fallback = torch.zeros((1, 48, 48), dtype=torch.float32)
            return fallback, label

    def get_class_counts(self):
        counts = Counter([s[1] for s in self.samples])
        return {CLASS_NAMES[i]: counts[i] for i in range(len(CLASS_NAMES))}

def get_transforms(image_size=48, augment=True):
    if augment:
        # Fast, SOTA augmentation for 48x48 facial images (reflection crop + flip + mild rotation)
        return transforms.Compose([
            transforms.RandomCrop(image_size, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

def compute_class_weights(manifest_path, num_classes=7):
    """Computes smoothed inverse frequency weights to handle class imbalance safely."""
    counts = Counter()
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2 and parts[1] in CLASS_TO_IDX:
                counts[CLASS_TO_IDX[parts[1]]] += 1
                
    total = sum(counts.values())
    max_count = max(counts.values())
    weights = []
    for i in range(num_classes):
        c = counts[i]
        if c > 0:
            # Smoothed inverse frequency weight (clamped to avoid gradient instability)
            w = (max_count / c) ** 0.5
            w = min(w, 4.0)  # clamp max ratio to 4.0
        else:
            w = 1.0
        weights.append(w)
        
    weights = torch.tensor(weights, dtype=torch.float32)
    # Normalize so mean weight is 1.0
    weights = weights / weights.mean()
    return weights
