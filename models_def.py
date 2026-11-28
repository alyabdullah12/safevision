"""
models_def.py — Specialized Modular Neural Architectures for Multimodal Surveillance

Defines modular, lightweight, high-performance PyTorch models for:
  1. SurveillanceActionNet: Spatial action classification (30 classes: 10 normal + 20 abnormal)
  2. SurveillanceSceneNet: Environment and safety scene classification (10 classes)
  3. SurveillanceExpressionNet: Facial expression classification (10 classes) with "Unknown" gate
  4. TemporalBehaviorGRU: Sequence model over pose & movement dynamics (T=16 sliding window)
  5. SurveillanceObjectClassifier: Specialized object classifier for the 10 surveillance items
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ---------------------------------------------------------------------------
# 1. Action Recognition Backbone
# ---------------------------------------------------------------------------

class SurveillanceActionNet(nn.Module):
    """High-efficiency robust ConvNet for 30 action classes."""

    def __init__(self, num_classes: int = 30):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 80x80

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 40x40

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 20x20

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(feat)


# ---------------------------------------------------------------------------
# 2. Scene / Environment Classifier
# ---------------------------------------------------------------------------

class SurveillanceSceneNet(nn.Module):
    """High-efficiency robust ConvNet for 10 environment/safety scenes."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 80x80

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 40x40

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(feat)


# ---------------------------------------------------------------------------
# 3. Facial Expression Model with Strict "Unknown" Gate
# ---------------------------------------------------------------------------

class SurveillanceExpressionNet(nn.Module):
    """
    Facial Expression Classifier for 10 classes with integrated face quality gating.
    Expression classes:
      0: Neutral, 1: Happy, 2: Sad, 3: Angry, 4: Fear,
      5: Surprise, 6: Disgust, 7: Distress, 8: Confused, 9: Unknown
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14

            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.classifier(feat)

    @staticmethod
    def evaluate_face_quality(
        face_crop: np.ndarray,
        min_dim: int = 32,
        blur_thresh: float = 40.0
    ) -> Tuple[bool, str]:
        """
        Ethical & Reliable Surveillance Gate:
        Verifies whether a face is sufficiently visible, sharp, and large enough.
        If face fails, returns (False, 'Unknown').
        """
        if face_crop is None or face_crop.size == 0:
            return False, "hidden_or_empty"

        h, w = face_crop.shape[:2]
        if w < min_dim or h < min_dim:
            return False, "too_small"

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < blur_thresh:
            return False, "blurred_or_low_res"

        # Check extreme brightness or shadow saturation
        mean_val = float(np.mean(gray))
        if mean_val < 20 or mean_val > 240:
            return False, "poor_lighting"

        return True, "valid"


# ---------------------------------------------------------------------------
# 4. Temporal Behavior GRU
# ---------------------------------------------------------------------------

class TemporalBehaviorGRU(nn.Module):
    """
    Temporal Behavior Analyzer processing a sliding sequence of T=16 motion vectors.
    Input shape: (batch_size, seq_len=16, feature_dim=24)
    Features per frame:
      - [0:2] Person center displacement (vx, vy)
      - [2:4] Bounding box aspect ratio & scale rate
      - [4:12] Upper body keypoints velocity (head, neck, wrists)
      - [12:18] Lower body keypoints velocity (hips, ankles)
      - [18] Posture orientation (0=vertical, 1=horizontal/fallen)
      - [19] Sudden collapse jerk (acceleration downwards)
      - [20:24] Interaction & spatial context flags
    """

    def __init__(self, input_dim: int = 24, hidden_dim: int = 64, num_classes: int = 8, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        # Pool across sequence or use last time step
        last_step = out[:, -1, :]
        return self.fc(last_step)


# ---------------------------------------------------------------------------
# 5. Object Classification Backbone
# ---------------------------------------------------------------------------

class SurveillanceObjectNet(nn.Module):
    """Lightweight CNN for classifying the 10 surveillance object crops."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))
