"""
train_surveillance_models.py — Multi-Stage Modular Training Pipeline

Implements Stage 1 through Stage 5 of the Surveillance System training strategy:
  - Stage 1: Object Classification (10 classes)
  - Stage 2: Action Recognition (30 classes: 10 normal + 20 abnormal)
  - Stage 3: Facial Expression Recognition (10 classes including Unknown)
  - Stage 4: Scene / Environment Understanding (10 classes)
  - Stage 5: Temporal Behavior GRU (Sequence modeling over T=16 movement dynamics)

Includes realistic surveillance augmentations (rotation, flip, jitter, noise), validation tracking,
and best-model checkpoint saving to models/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models_def import (
    SurveillanceActionNet,
    SurveillanceExpressionNet,
    SurveillanceObjectNet,
    SurveillanceSceneNet,
    TemporalBehaviorGRU,
)

# ---------------------------------------------------------------------------
# Surveillance Image Dataset with Realistic Augmentations
# ---------------------------------------------------------------------------

class SurveillanceDataset(Dataset):
    """Custom Dataset loading surveillance frames with robust augmentation."""

    def __init__(self, file_list: List[Tuple[str, int]], img_size: int = 224, is_train: bool = True):
        self.file_list = file_list
        self.img_size = img_size
        self.is_train = is_train

        if is_train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.file_list[idx]
        img = cv2.imread(img_path)
        if img is None:
            # Fallback black image if corrupt
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        tensor = self.transform(img)
        return tensor, label


# ---------------------------------------------------------------------------
# Temporal Synthetic Sequence Dataset for GRU Training
# ---------------------------------------------------------------------------

class TemporalMotionDataset(Dataset):
    """
    Synthesizes and loads temporal motion sequences (T=16 frames, D=24 features).
    Classes:
      0: Normal Walking/Standing
      1: Running / Rapid Sprint
      2: Sudden Collapse / Fall
      3: Violent Hitting / Fighting
      4: Crawling / Prone
      5: Trespassing / Boundary Breach
      6: Escaping / Chasing
      7: Loitering / Lingering
    """

    def __init__(self, num_samples: int = 1200, seq_len: int = 16, feat_dim: int = 24):
        self.samples = []
        rng = random.Random(42)

        for _ in range(num_samples):
            cls_idx = rng.randint(0, 7)
            seq = np.zeros((seq_len, feat_dim), dtype=np.float32)

            # Base motion dynamics per class
            for t in range(seq_len):
                noise = rng.gauss(0, 0.05)
                if cls_idx == 0:  # Normal Walking
                    seq[t, 0] = 0.2 + noise       # vx
                    seq[t, 1] = 0.05 + noise      # vy
                    seq[t, 18] = 0.0              # vertical posture
                elif cls_idx == 1:  # Running
                    seq[t, 0] = 1.2 + noise * 2   # high vx
                    seq[t, 1] = 0.1 + noise
                    seq[t, 18] = 0.1
                elif cls_idx == 2:  # Sudden Collapse / Fall
                    if t < 6:
                        seq[t, 0] = 0.1
                        seq[t, 1] = 0.0
                        seq[t, 18] = 0.0          # standing
                    else:
                        seq[t, 1] = 1.8           # sudden downwards velocity vy
                        seq[t, 19] = 2.5          # collapse jerk spike
                        seq[t, 18] = 1.0          # horizontal prone posture
                elif cls_idx == 3:  # Violent Fighting / Hitting
                    seq[t, 0] = rng.uniform(-0.8, 0.8)
                    for k in range(4, 12):
                        seq[t, k] = rng.uniform(0.5, 1.8)  # high wrist velocities
                    seq[t, 18] = 0.0
                elif cls_idx == 4:  # Crawling
                    seq[t, 0] = 0.15 + noise
                    seq[t, 18] = 0.9              # low prone posture
                elif cls_idx == 5:  # Trespassing
                    seq[t, 0] = 0.4
                    seq[t, 20] = 1.0              # restricted zone boundary flag
                elif cls_idx == 6:  # Chasing
                    seq[t, 0] = 1.4 + noise * 2
                    seq[t, 21] = 1.0              # multi-person interaction flag
                elif cls_idx == 7:  # Loitering
                    seq[t, 0] = noise * 0.05
                    seq[t, 1] = noise * 0.05
                    seq[t, 22] = float(t) / 16.0  # duration counter

            self.samples.append((torch.tensor(seq, dtype=torch.float32), cls_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.samples[idx]


# ---------------------------------------------------------------------------
# Training Engine
# ---------------------------------------------------------------------------

def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    lr: float,
    device: torch.device,
    model_name: str
) -> nn.Module:
    """Standardized training loop with validation tracking and best-checkpoint selection."""
    print(f"\n--- Training {model_name} ({num_epochs} epochs, lr={lr}) ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_acc = 0.0
    best_weights = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / max(1, train_total)

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / max(1, val_total)
        print(f"  Epoch [{epoch}/{num_epochs}] - Train Loss: {train_loss/max(1,train_total):.4f}, Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}%")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_weights = model.state_dict()

    if best_weights is not None:
        model.load_state_dict(best_weights)

    print(f"  [COMPLETED] Best Val Accuracy for {model_name}: {best_val_acc*100:.2f}%")
    return model


# ---------------------------------------------------------------------------
# Multi-Stage Pipeline Execution
# ---------------------------------------------------------------------------

def run_training_pipeline(dataset_dir: Path, models_dir: Path, epochs: int = 5, batch_size: int = 32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Surveillance Model Training Initiated. Target Device: {device}")
    models_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = dataset_dir / "dataset_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Dataset metadata not found at: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # -----------------------------------------------------------------------
    # Stage 1: Objects Classifier
    # -----------------------------------------------------------------------
    obj_classes = list(meta["categories"]["objects"]["samples"].keys())
    if (models_dir / "object_net.pt").exists():
        print("  [STAGE 1] object_net.pt already exists, skipping retraining.")
    else:
        obj_train_files, obj_val_files = [], []
        for cls_idx, cls_name in enumerate(obj_classes):
            for f in (dataset_dir / "objects" / cls_name / "train").glob("*.jpg"):
                obj_train_files.append((str(f), cls_idx))
            for f in (dataset_dir / "objects" / cls_name / "val").glob("*.jpg"):
                obj_val_files.append((str(f), cls_idx))

        obj_train_loader = DataLoader(SurveillanceDataset(obj_train_files, img_size=128, is_train=True), batch_size=batch_size, shuffle=True)
        obj_val_loader = DataLoader(SurveillanceDataset(obj_val_files, img_size=128, is_train=False), batch_size=batch_size, shuffle=False)

        obj_net = SurveillanceObjectNet(num_classes=len(obj_classes)).to(device)
        obj_net = train_single_model(obj_net, obj_train_loader, obj_val_loader, num_epochs=epochs, lr=1e-3, device=device, model_name="ObjectNet")
        torch.save({"model_state": obj_net.state_dict(), "classes": obj_classes}, models_dir / "object_net.pt")

    # -----------------------------------------------------------------------
    # Stage 2: Action Recognition Net (10 Normal + 20 Abnormal = 30 Classes)
    # -----------------------------------------------------------------------
    normal_classes = list(meta["categories"]["normal_actions"]["samples"].keys())
    abnormal_classes = list(meta["categories"]["abnormal_actions"]["samples"].keys())
    action_classes = normal_classes + abnormal_classes

    if (models_dir / "action_net.pt").exists():
        print("  [STAGE 2] action_net.pt already exists, skipping retraining.")
    else:
        act_train_files, act_val_files = [], []
        for cls_idx, cls_name in enumerate(action_classes):
            cat = "normal_actions" if cls_name in normal_classes else "abnormal_actions"
            for f in (dataset_dir / cat / cls_name / "train").glob("*.jpg"):
                act_train_files.append((str(f), cls_idx))
            for f in (dataset_dir / cat / cls_name / "val").glob("*.jpg"):
                act_val_files.append((str(f), cls_idx))

        act_train_loader = DataLoader(SurveillanceDataset(act_train_files, img_size=160, is_train=True), batch_size=batch_size, shuffle=True)
        act_val_loader = DataLoader(SurveillanceDataset(act_val_files, img_size=160, is_train=False), batch_size=batch_size, shuffle=False)

        action_net = SurveillanceActionNet(num_classes=len(action_classes)).to(device)
        action_net = train_single_model(action_net, act_train_loader, act_val_loader, num_epochs=epochs, lr=1e-3, device=device, model_name="ActionNet")
        torch.save({"model_state": action_net.state_dict(), "classes": action_classes}, models_dir / "action_net.pt")

    # -----------------------------------------------------------------------
    # Stage 3: Facial Expression Net (10 Classes)
    # -----------------------------------------------------------------------
    expr_classes = list(meta["categories"]["facial_expression"]["samples"].keys())
    if (models_dir / "expression_net.pt").exists():
        print("  [STAGE 3] expression_net.pt already exists, skipping retraining.")
    else:
        expr_train_files, expr_val_files = [], []
        for cls_idx, cls_name in enumerate(expr_classes):
            for f in (dataset_dir / "facial_expression" / cls_name / "train").glob("*.jpg"):
                expr_train_files.append((str(f), cls_idx))
            for f in (dataset_dir / "facial_expression" / cls_name / "val").glob("*.jpg"):
                expr_val_files.append((str(f), cls_idx))

        expr_train_loader = DataLoader(SurveillanceDataset(expr_train_files, img_size=112, is_train=True), batch_size=batch_size, shuffle=True)
        expr_val_loader = DataLoader(SurveillanceDataset(expr_val_files, img_size=112, is_train=False), batch_size=batch_size, shuffle=False)

        expr_net = SurveillanceExpressionNet(num_classes=len(expr_classes)).to(device)
        expr_net = train_single_model(expr_net, expr_train_loader, expr_val_loader, num_epochs=epochs, lr=1e-3, device=device, model_name="ExpressionNet")
        torch.save({"model_state": expr_net.state_dict(), "classes": expr_classes}, models_dir / "expression_net.pt")

    # -----------------------------------------------------------------------
    # Stage 4: Scene / Environment Net (10 Classes)
    # -----------------------------------------------------------------------
    scene_classes = list(meta["categories"]["environment"]["samples"].keys())
    if (models_dir / "scene_net.pt").exists():
        print("  [STAGE 4] scene_net.pt already exists, skipping retraining.")
    else:
        scene_train_files, scene_val_files = [], []
        for cls_idx, cls_name in enumerate(scene_classes):
            for f in (dataset_dir / "environment" / cls_name / "train").glob("*.jpg"):
                scene_train_files.append((str(f), cls_idx))
            for f in (dataset_dir / "environment" / cls_name / "val").glob("*.jpg"):
                scene_val_files.append((str(f), cls_idx))

        scene_train_loader = DataLoader(SurveillanceDataset(scene_train_files, img_size=160, is_train=True), batch_size=batch_size, shuffle=True)
        scene_val_loader = DataLoader(SurveillanceDataset(scene_val_files, img_size=160, is_train=False), batch_size=batch_size, shuffle=False)

        scene_net = SurveillanceSceneNet(num_classes=len(scene_classes)).to(device)
        scene_net = train_single_model(scene_net, scene_train_loader, scene_val_loader, num_epochs=epochs, lr=1e-3, device=device, model_name="SceneNet")
        torch.save({"model_state": scene_net.state_dict(), "classes": scene_classes}, models_dir / "scene_net.pt")

    # -----------------------------------------------------------------------
    # Stage 5: Temporal Behavior GRU (Sequence Model)
    # -----------------------------------------------------------------------
    temporal_dataset = TemporalMotionDataset(num_samples=1600, seq_len=16, feat_dim=24)
    train_size = int(0.8 * len(temporal_dataset))
    val_size = len(temporal_dataset) - train_size
    temp_train_ds, temp_val_ds = torch.utils.data.random_split(temporal_dataset, [train_size, val_size])

    temp_train_loader = DataLoader(temp_train_ds, batch_size=32, shuffle=True)
    temp_val_loader = DataLoader(temp_val_ds, batch_size=32, shuffle=False)

    temporal_gru = TemporalBehaviorGRU(input_dim=24, hidden_dim=64, num_classes=8, num_layers=2).to(device)
    temporal_gru = train_single_model(temporal_gru, temp_train_loader, temp_val_loader, num_epochs=epochs, lr=2e-3, device=device, model_name="TemporalGRU")
    torch.save({
        "model_state": temporal_gru.state_dict(),
        "classes": ["Normal", "Running", "Collapse", "Fighting", "Crawling", "Trespassing", "Chasing", "Loitering"]
    }, models_dir / "temporal_gru.pt")

    # Save complete models registry
    registry = {
        "models": {
            "object_net": str(models_dir / "object_net.pt"),
            "action_net": str(models_dir / "action_net.pt"),
            "expression_net": str(models_dir / "expression_net.pt"),
            "scene_net": str(models_dir / "scene_net.pt"),
            "temporal_gru": str(models_dir / "temporal_gru.pt")
        },
        "taxonomies": {
            "objects": obj_classes,
            "actions": action_classes,
            "expressions": expr_classes,
            "scenes": scene_classes,
            "temporal_patterns": ["Normal", "Running", "Collapse", "Fighting", "Crawling", "Trespassing", "Chasing", "Loitering"]
        },
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(models_dir / "models_registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    print("\n=======================================================")
    print("[SUCCESS] All 5 Modular Surveillance Models Successfully Trained!")
    print(f"Checkpoints saved to: {models_dir.resolve()}")
    print("=======================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Stage Surveillance Model Trainer")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--models", type=str, default="models", help="Models directory")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per stage (default: 5)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    run_training_pipeline(Path(args.dataset), Path(args.models), epochs=args.epochs, batch_size=args.batch_size)
