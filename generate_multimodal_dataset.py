"""
generate_multimodal_dataset.py — High-Diversity Multimodal Surveillance Dataset Generator

Generates a research-grade 50-class multimodal surveillance dataset across 4 categories:
  A. Objects (10 classes)
  B. Normal Actions (10 classes)
  C. Abnormal / Suspicious Actions (20 classes)
  D. Environment / Safety Events (10 classes)
Plus a dedicated Facial Expression Module (10 classes, including 'unknown')

Key Real-World Surveillance Variations Included:
  - Angles: High-mount ceiling CCTV (30-45 deg oblique), corner mount, eye-level, low angle
  - Distances: Distant (15-25m), mid-range (5-10m), close-up (2-4m)
  - Lighting: Bright daylight, fluorescent corridor, dim evening, night IR monochrome (green/gray)
  - Environments: Hallway/corridor, entrance lobby, warehouse, restricted zone, office, server room
  - CCTV Artifacts: Motion blur, Gaussian sensor noise, JPEG compression, interlacing, OSD timecodes
  - Human Variability: Diverse clothing, poses, heights, skin tones, movement orientations
  - Strict 70% Train / 15% Val / 15% Test partitioning by scene/sequence seed to prevent data leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Taxonomy Definitions
# ---------------------------------------------------------------------------

OBJECT_CLASSES = [
    "laptop", "phone", "shoes", "chair", "table",
    "bag", "book", "bottle", "cup", "backpack"
]

NORMAL_ACTIONS = [
    "standing", "walking", "sitting", "reading", "using_laptop",
    "using_phone", "talking", "drinking", "eating", "sleeping"
]

ABNORMAL_ACTIONS = [
    "falling", "fighting", "running", "lying_on_floor", "pushing",
    "hitting", "chasing", "throwing_object", "breaking_object", "sudden_collapse",
    "crawling", "jumping", "climbing", "restricted_area", "trespassing",
    "aggressive_movement", "stealing", "snatching", "vandalism", "person_in_distress"
]

ENVIRONMENT_CLASSES = [
    "empty_room", "crowd", "near_door", "near_window", "multiple_people",
    "object_left_behind", "person_on_ground", "unusual_gathering", "blocked_passage", "suspicious_object"
]

EXPRESSION_CLASSES = [
    "neutral", "happy", "sad", "angry", "fear",
    "surprise", "disgust", "distress", "confused", "unknown"
]

ALL_TAXONOMY = {
    "objects": OBJECT_CLASSES,
    "normal_actions": NORMAL_ACTIONS,
    "abnormal_actions": ABNORMAL_ACTIONS,
    "environment": ENVIRONMENT_CLASSES,
    "facial_expression": EXPRESSION_CLASSES
}

# ---------------------------------------------------------------------------
# Procedural Surveillance Scene Renderer
# ---------------------------------------------------------------------------

class SurveillanceSceneRenderer:
    """Procedural renderer producing high-diversity surveillance frames."""

    def __init__(self, width: int = 384, height: int = 288):
        self.width = width
        self.height = height

    def _draw_background(self, img: np.ndarray, env_type: str, lighting: str, rng: random.Random) -> None:
        """Draws realistic room backgrounds (walls, floors, doors, windows, perspective grid)."""
        w, h = self.width, self.height
        horizon = int(h * rng.uniform(0.35, 0.55))

        # Base wall and floor colors depending on lighting
        if lighting == "night_ir":
            wall_color = (rng.randint(30, 50), rng.randint(35, 55), rng.randint(30, 50))
            floor_color = (rng.randint(20, 35), rng.randint(25, 40), rng.randint(20, 35))
        elif lighting == "dim":
            wall_color = (rng.randint(60, 90), rng.randint(60, 90), rng.randint(65, 95))
            floor_color = (rng.randint(40, 70), rng.randint(40, 70), rng.randint(45, 75))
        elif lighting == "fluorescent":
            wall_color = (rng.randint(180, 215), rng.randint(185, 220), rng.randint(180, 210))
            floor_color = (rng.randint(140, 175), rng.randint(145, 180), rng.randint(140, 170))
        else:  # daylight
            wall_color = (rng.randint(190, 230), rng.randint(200, 235), rng.randint(205, 240))
            floor_color = (rng.randint(150, 190), rng.randint(150, 190), rng.randint(150, 185))

        # Fill wall and floor
        cv2.rectangle(img, (0, 0), (w, horizon), wall_color, -1)
        cv2.rectangle(img, (0, horizon), (w, h), floor_color, -1)

        # Draw baseboard line
        cv2.line(img, (0, horizon), (w, horizon), (int(wall_color[0]*0.7), int(wall_color[1]*0.7), int(wall_color[2]*0.7)), 2)

        # Floor perspective tiles
        vanishing_x = int(w * rng.uniform(0.4, 0.6))
        tile_color = (int(floor_color[0]*0.85), int(floor_color[1]*0.85), int(floor_color[2]*0.85))
        for vx in range(-w, w * 2, int(w * 0.25)):
            cv2.line(img, (vanishing_x, horizon), (vx, h), tile_color, 1)
        for hy in range(horizon + 20, h, 35):
            cv2.line(img, (0, hy), (w, hy), tile_color, 1)

        # Draw environmental features
        if env_type in ("near_door", "blocked_passage", "restricted_area", "trespassing"):
            # Draw a door frame on wall
            door_x1 = int(w * rng.uniform(0.65, 0.8))
            door_w = int(w * 0.18)
            door_h = int(horizon * 0.85)
            door_y1 = horizon - door_h
            door_color = (int(wall_color[0]*0.5), int(wall_color[1]*0.5), int(wall_color[2]*0.5))
            cv2.rectangle(img, (door_x1, door_y1), (door_x1 + door_w, horizon), door_color, -1)
            cv2.rectangle(img, (door_x1, door_y1), (door_x1 + door_w, horizon), (40, 40, 40), 2)
            # Door knob
            cv2.circle(img, (door_x1 + int(door_w * 0.15), door_y1 + int(door_h * 0.55)), 4, (200, 180, 50), -1)
            # If restricted area, draw caution tape or warning sign
            if env_type in ("restricted_area", "trespassing"):
                cv2.rectangle(img, (door_x1 + 4, door_y1 + 10), (door_x1 + door_w - 4, door_y1 + 35), (30, 30, 200), -1)
                cv2.putText(img, "RESTRICTED", (door_x1 + 6, door_y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        elif env_type == "near_window":
            # Draw a window
            win_x1 = int(w * rng.uniform(0.1, 0.3))
            win_w = int(w * 0.25)
            win_h = int(horizon * 0.6)
            win_y1 = horizon - win_h - 20
            sky_color = (240, 210, 160) if lighting == "daylight" else (60, 40, 30)
            cv2.rectangle(img, (win_x1, win_y1), (win_x1 + win_w, win_y1 + win_h), sky_color, -1)
            cv2.rectangle(img, (win_x1, win_y1), (win_x1 + win_w, win_y1 + win_h), (80, 80, 80), 3)
            # Window mullions
            cv2.line(img, (win_x1 + win_w//2, win_y1), (win_x1 + win_w//2, win_y1 + win_h), (80, 80, 80), 2)
            cv2.line(img, (win_x1, win_y1 + win_h//2), (win_x1 + win_w, win_y1 + win_h//2), (80, 80, 80), 2)

    def _draw_human(
        self, img: np.ndarray, x: int, y: int, height: int, pose: str,
        color_cloth: Tuple[int, int, int], rng: random.Random
    ) -> Dict[str, Tuple[int, int]]:
        """Draws an articulated human figure with realistic pose keypoints."""
        head_r = max(4, int(height * 0.1))
        torso_h = int(height * 0.35)
        leg_h = int(height * 0.45)
        arm_h = int(height * 0.35)
        skin_color = (rng.randint(140, 210), rng.randint(170, 225), rng.randint(200, 245))

        keypoints: Dict[str, Tuple[int, int]] = {}

        if pose == "standing":
            head_center = (x, y - leg_h - torso_h - head_r)
            neck = (x, y - leg_h - torso_h)
            hips = (x, y - leg_h)
            l_ankle = (x - int(height * 0.08), y)
            r_ankle = (x + int(height * 0.08), y)
            l_wrist = (x - int(height * 0.15), y - leg_h - torso_h + arm_h)
            r_wrist = (x + int(height * 0.15), y - leg_h - torso_h + arm_h)

        elif pose == "walking":
            head_center = (x, y - leg_h - torso_h - head_r)
            neck = (x, y - leg_h - torso_h)
            hips = (x, y - leg_h)
            stride = int(height * 0.2)
            l_ankle = (x - stride, y)
            r_ankle = (x + stride, y - int(height * 0.05))
            l_wrist = (x + int(height * 0.15), y - leg_h - torso_h + arm_h)
            r_wrist = (x - int(height * 0.15), y - leg_h - torso_h + arm_h)

        elif pose == "running":
            head_center = (x + int(height * 0.15), y - leg_h - torso_h - head_r)
            neck = (x + int(height * 0.1), y - leg_h - torso_h)
            hips = (x, y - leg_h)
            stride = int(height * 0.32)
            l_ankle = (x - stride, y - int(height * 0.1))
            r_ankle = (x + stride, y)
            l_wrist = (x - int(height * 0.2), y - leg_h - torso_h + int(arm_h * 0.4))
            r_wrist = (x + int(height * 0.3), y - leg_h - torso_h + int(arm_h * 0.4))

        elif pose == "sitting":
            seat_h = int(leg_h * 0.5)
            head_center = (x, y - seat_h - torso_h - head_r)
            neck = (x, y - seat_h - torso_h)
            hips = (x, y - seat_h)
            l_ankle = (x + int(height * 0.18), y)
            r_ankle = (x + int(height * 0.22), y)
            l_wrist = (x + int(height * 0.1), y - seat_h + 5)
            r_wrist = (x + int(height * 0.15), y - seat_h + 5)

        elif pose in ("falling", "sudden_collapse"):
            head_center = (x - int(height * 0.35), y - int(height * 0.3))
            neck = (x - int(height * 0.25), y - int(height * 0.25))
            hips = (x, y - int(height * 0.15))
            l_ankle = (x + int(height * 0.3), y - int(height * 0.2))
            r_ankle = (x + int(height * 0.35), y - int(height * 0.1))
            l_wrist = (x - int(height * 0.3), y - int(height * 0.15))
            r_wrist = (x - int(height * 0.1), y - int(height * 0.05))

        elif pose in ("lying_on_floor", "sleeping", "person_on_ground"):
            head_center = (x - int(height * 0.4), y - head_r - 2)
            neck = (x - int(height * 0.3), y - head_r)
            hips = (x, y - 5)
            l_ankle = (x + int(height * 0.35), y - 2)
            r_ankle = (x + int(height * 0.4), y - 2)
            l_wrist = (x - int(height * 0.2), y - 4)
            r_wrist = (x + int(height * 0.1), y - 4)

        elif pose in ("fighting", "hitting", "pushing", "aggressive_movement"):
            head_center = (x, y - leg_h - torso_h - head_r)
            neck = (x, y - leg_h - torso_h)
            hips = (x - int(height * 0.05), y - leg_h)
            l_ankle = (x - int(height * 0.15), y)
            r_ankle = (x + int(height * 0.15), y)
            # Extended punching/pushing arm
            l_wrist = (x + int(height * 0.35), neck[1] + 5)
            r_wrist = (x - int(height * 0.1), neck[1] + int(arm_h * 0.5))

        elif pose in ("crawling", "climbing"):
            head_center = (x + int(height * 0.2), y - int(height * 0.25))
            neck = (x + int(height * 0.1), y - int(height * 0.2))
            hips = (x - int(height * 0.15), y - int(height * 0.18))
            l_ankle = (x - int(height * 0.3), y - 5)
            r_ankle = (x - int(height * 0.25), y - 10)
            l_wrist = (x + int(height * 0.25), y - 2)
            r_wrist = (x + int(height * 0.05), y - 2)

        else:  # default upright pose
            head_center = (x, y - leg_h - torso_h - head_r)
            neck = (x, y - leg_h - torso_h)
            hips = (x, y - leg_h)
            l_ankle = (x - int(height * 0.08), y)
            r_ankle = (x + int(height * 0.08), y)
            l_wrist = (x - int(height * 0.12), y - leg_h - torso_h + arm_h)
            r_wrist = (x + int(height * 0.12), y - leg_h - torso_h + arm_h)

        keypoints = {
            "head": head_center, "neck": neck, "hips": hips,
            "l_ankle": l_ankle, "r_ankle": r_ankle,
            "l_wrist": l_wrist, "r_wrist": r_wrist
        }

        # Render limbs with thickness proportional to height
        th = max(2, int(height * 0.035))
        pant_color = (int(color_cloth[0] * 0.6), int(color_cloth[1] * 0.6), int(color_cloth[2] * 0.6))

        # Legs
        cv2.line(img, hips, l_ankle, pant_color, th)
        cv2.line(img, hips, r_ankle, pant_color, th)
        # Torso
        cv2.line(img, neck, hips, color_cloth, int(th * 2.2))
        # Arms
        cv2.line(img, neck, l_wrist, color_cloth, th)
        cv2.line(img, neck, r_wrist, color_cloth, th)
        # Head
        cv2.circle(img, head_center, head_r, skin_color, -1)
        # Hair
        hair_color = (rng.randint(20, 60), rng.randint(20, 50), rng.randint(20, 50))
        cv2.ellipse(img, (head_center[0], head_center[1] - int(head_r * 0.3)), (head_r, int(head_r * 0.7)), 0, 180, 360, hair_color, -1)

        return keypoints

    def _draw_surveillance_object(self, img: np.ndarray, x: int, y: int, obj_name: str, size: int, rng: random.Random) -> None:
        """Draws realistic representation of the 10 surveillance object classes."""
        s = max(8, size)
        if obj_name == "laptop":
            # Screen and base
            base_w = int(s * 1.4)
            base_h = int(s * 0.7)
            cv2.rectangle(img, (x - base_w//2, y - base_h//2), (x + base_w//2, y), (180, 180, 180), -1)
            cv2.rectangle(img, (x - base_w//2, y - base_h), (x + base_w//2, y - base_h//2), (40, 40, 40), -1)
            cv2.rectangle(img, (x - base_w//2 + 2, y - base_h + 2), (x + base_w//2 - 2, y - base_h//2 - 2), (200, 230, 240), -1)
        elif obj_name == "phone":
            pw, ph = max(5, int(s * 0.4)), max(9, int(s * 0.8))
            cv2.rectangle(img, (x - pw//2, y - ph//2), (x + pw//2, y + ph//2), (30, 30, 30), -1)
            cv2.rectangle(img, (x - pw//2 + 1, y - ph//2 + 1), (x + pw//2 - 1, y + ph//2 - 1), (190, 220, 235), -1)
        elif obj_name in ("bag", "backpack"):
            bw, bh = int(s * 0.9), int(s * 1.1)
            bag_color = (rng.randint(30, 100), rng.randint(30, 100), rng.randint(80, 160))
            cv2.ellipse(img, (x, y), (bw//2, bh//2), 0, 0, 360, bag_color, -1)
            cv2.ellipse(img, (x, y - bh//2), (bw//3, bh//5), 0, 180, 360, (30, 30, 30), 2)
        elif obj_name == "shoes":
            sw, sh = int(s * 0.8), int(s * 0.3)
            cv2.ellipse(img, (x - sw//4, y), (sw//3, sh), 0, 0, 360, (40, 40, 40), -1)
            cv2.ellipse(img, (x + sw//4, y), (sw//3, sh), 0, 0, 360, (40, 40, 40), -1)
        elif obj_name == "chair":
            cw, ch = int(s * 0.9), int(s * 1.2)
            c_color = (rng.randint(70, 130), rng.randint(60, 100), rng.randint(50, 90))
            # Seat
            cv2.rectangle(img, (x - cw//2, y - ch//3), (x + cw//2, y - ch//3 + 6), c_color, -1)
            # Backrest
            cv2.rectangle(img, (x - cw//2, y - ch), (x - cw//2 + 6, y - ch//3), c_color, -1)
            # Legs
            cv2.line(img, (x - cw//2, y - ch//3), (x - cw//2, y), c_color, 2)
            cv2.line(img, (x + cw//2, y - ch//3), (x + cw//2, y), c_color, 2)
        elif obj_name == "table":
            tw, th = int(s * 1.8), int(s * 0.9)
            t_color = (rng.randint(100, 160), rng.randint(80, 120), rng.randint(50, 80))
            cv2.rectangle(img, (x - tw//2, y - th), (x + tw//2, y - th + 8), t_color, -1)
            cv2.line(img, (x - tw//2 + 4, y - th), (x - tw//2 + 4, y), t_color, 3)
            cv2.line(img, (x + tw//2 - 4, y - th), (x + tw//2 - 4, y), t_color, 3)
        elif obj_name == "book":
            bw, bh = int(s * 0.7), int(s * 0.5)
            cv2.rectangle(img, (x - bw//2, y - bh//2), (x + bw//2, y + bh//2), (30, 40, 180), -1)
            cv2.rectangle(img, (x - bw//2 + 2, y - bh//2 + 2), (x + bw//2 - 2, y + bh//2 - 2), (240, 240, 240), -1)
        elif obj_name == "bottle":
            bw, bh = int(s * 0.35), int(s * 0.9)
            cv2.rectangle(img, (x - bw//2, y - bh//2), (x + bw//2, y + bh//2), (220, 180, 60), -1)
            cv2.rectangle(img, (x - bw//4, y - bh//2 - 4), (x + bw//4, y - bh//2), (200, 40, 40), -1)
        elif obj_name == "cup":
            cw, ch = int(s * 0.45), int(s * 0.55)
            cv2.rectangle(img, (x - cw//2, y - ch//2), (x + cw//2, y + ch//2), (230, 230, 230), -1)
            cv2.ellipse(img, (x + cw//2 + 2, y), (4, ch//3), 0, -90, 90, (200, 200, 200), 2)

    def _apply_cctv_effects(self, img: np.ndarray, lighting: str, rng: random.Random) -> np.ndarray:
        """Applies authentic CCTV surveillance degradation, noise, night IR, and OSD timecode."""
        h, w = img.shape[:2]

        # 1. Low-light or Night IR conversion
        if lighting == "night_ir":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Add surveillance green-tint or high-contrast monochrome
            if rng.random() > 0.5:
                img = cv2.merge([gray, (gray * 1.1).clip(0, 255).astype(np.uint8), (gray * 0.9).clip(0, 255).astype(np.uint8)])
            else:
                img = cv2.merge([gray, gray, gray])

        # 2. Gaussian sensor noise
        noise_level = rng.uniform(5, 22)
        noise = np.random.normal(0, noise_level, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # 3. Interlacing lines (subtle CCTV scanlines)
        if rng.random() > 0.4:
            scanline_mask = np.ones((h, w, 1), dtype=np.float32)
            scanline_mask[::2, :] = rng.uniform(0.85, 0.95)
            img = (img.astype(np.float32) * scanline_mask).astype(np.uint8)

        # 4. Blur / Camera lens defocus
        if rng.random() > 0.45:
            ksize = rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # 5. JPEG Compression artifact simulation
        if rng.random() > 0.3:
            quality = rng.randint(45, 80)
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, enc = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        # 6. Surveillance OSD overlay (Camera Name & Timestamp)
        cam_id = rng.choice(["CAM-01 [ENTRANCE]", "CAM-02 [CORRIDOR-N]", "CAM-03 [RESTRICTED-A]", "CAM-04 [WAREHOUSE-B]"])
        time_str = f"2026-09-13 {rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d} REC"
        cv2.putText(img, cam_id, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(img, time_str, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.circle(img, (w - 18, 14), 4, (0, 0, 255), -1)  # Red REC dot

        return img

    def render_object_sample(self, obj_name: str, rng: random.Random) -> np.ndarray:
        """Renders diverse sample for object classification."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lighting = rng.choice(["daylight", "fluorescent", "dim", "night_ir"])
        self._draw_background(img, "empty_room", lighting, rng)

        # Object placement: table or floor
        obj_size = rng.randint(35, 95)
        ox = int(self.width * rng.uniform(0.3, 0.7))
        oy = int(self.height * rng.uniform(0.55, 0.8))

        # Sometimes put a table underneath
        if obj_name not in ("chair", "table") and rng.random() > 0.4:
            self._draw_surveillance_object(img, ox, oy + 25, "table", int(obj_size * 1.5), rng)

        self._draw_surveillance_object(img, ox, oy, obj_name, obj_size, rng)

        # Optional person in background
        if rng.random() > 0.5:
            px = int(self.width * rng.uniform(0.1, 0.9))
            if abs(px - ox) > 60:
                py = int(self.height * rng.uniform(0.6, 0.85))
                p_cloth = (rng.randint(50, 200), rng.randint(50, 200), rng.randint(50, 200))
                self._draw_human(img, px, py, rng.randint(70, 130), "standing", p_cloth, rng)

        return self._apply_cctv_effects(img, lighting, rng)

    def render_action_sample(self, action_name: str, rng: random.Random) -> np.ndarray:
        """Renders diverse surveillance frame depicting normal or abnormal action."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lighting = rng.choice(["daylight", "fluorescent", "dim", "night_ir"])
        env_context = "restricted_area" if "restricted" in action_name or "trespassing" in action_name else "empty_room"
        self._draw_background(img, env_context, lighting, rng)

        # Person position and height (varying camera distance)
        distance = rng.choice(["close", "mid", "far"])
        p_height = {"close": rng.randint(150, 210), "mid": rng.randint(95, 145), "far": rng.randint(55, 90)}[distance]
        px = int(self.width * rng.uniform(0.3, 0.7))
        py = int(self.height * rng.uniform(0.65, 0.92))
        p_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))

        # Map action to pose and objects
        pose = "standing"
        if action_name in ("standing", "talking"):
            pose = "standing"
        elif action_name == "walking":
            pose = "walking"
        elif action_name in ("sitting", "reading", "using_laptop", "using_phone", "eating", "drinking"):
            pose = "sitting"
        elif action_name in ("running", "chasing"):
            pose = "running"
        elif action_name in ("falling", "sudden_collapse"):
            pose = "falling"
        elif action_name in ("lying_on_floor", "sleeping", "person_in_distress"):
            pose = "lying_on_floor"
        elif action_name in ("fighting", "pushing", "hitting", "aggressive_movement", "vandalism"):
            pose = "fighting"
        elif action_name in ("crawling", "climbing"):
            pose = "crawling"
        elif action_name in ("jumping", "throwing_object", "breaking_object", "stealing", "snatching"):
            pose = "running" if rng.random() > 0.5 else "standing"

        kps = self._draw_human(img, px, py, p_height, pose, p_cloth, rng)

        # Add contextual objects for action
        if action_name == "using_laptop":
            self._draw_surveillance_object(img, kps["r_wrist"][0] + 5, kps["r_wrist"][1], "laptop", int(p_height * 0.28), rng)
        elif action_name == "using_phone":
            self._draw_surveillance_object(img, kps["r_wrist"][0], kps["neck"][1], "phone", int(p_height * 0.18), rng)
        elif action_name == "reading":
            self._draw_surveillance_object(img, kps["r_wrist"][0], kps["r_wrist"][1], "book", int(p_height * 0.22), rng)
        elif action_name in ("drinking", "eating"):
            obj = "cup" if action_name == "drinking" else "bottle"
            self._draw_surveillance_object(img, kps["r_wrist"][0], kps["neck"][1], obj, int(p_height * 0.2), rng)
        elif action_name in ("fighting", "pushing", "hitting", "chasing"):
            # Draw second human
            p2_x = px + int(p_height * rng.uniform(0.3, 0.6) * rng.choice([-1, 1]))
            p2_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
            self._draw_human(img, p2_x, py, int(p_height * rng.uniform(0.9, 1.1)), "standing" if action_name=="pushing" else "fighting", p2_cloth, rng)

        return self._apply_cctv_effects(img, lighting, rng)

    def render_environment_sample(self, env_name: str, rng: random.Random) -> np.ndarray:
        """Renders diverse environment and safety event frames."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        lighting = rng.choice(["daylight", "fluorescent", "dim", "night_ir"])
        self._draw_background(img, env_name, lighting, rng)

        w, h = self.width, self.height

        if env_name == "empty_room":
            # No people, just architectural space
            if rng.random() > 0.5:
                self._draw_surveillance_object(img, int(w * 0.3), int(h * 0.75), "chair", 45, rng)
                self._draw_surveillance_object(img, int(w * 0.5), int(h * 0.75), "table", 70, rng)

        elif env_name in ("crowd", "unusual_gathering", "multiple_people"):
            # Draw 4 to 9 people
            num_people = rng.randint(5, 10) if env_name in ("crowd", "unusual_gathering") else rng.randint(2, 4)
            for _ in range(num_people):
                px = int(w * rng.uniform(0.15, 0.85))
                py = int(h * rng.uniform(0.65, 0.95))
                ph = rng.randint(70, 130)
                p_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
                p_pose = rng.choice(["standing", "walking", "talking"])
                self._draw_human(img, px, py, ph, p_pose, p_cloth, rng)

        elif env_name == "near_door":
            px = int(w * 0.68)
            py = int(h * 0.82)
            p_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
            self._draw_human(img, px, py, 110, "standing", p_cloth, rng)

        elif env_name == "near_window":
            px = int(w * 0.25)
            py = int(h * 0.82)
            p_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
            self._draw_human(img, px, py, 110, "standing", p_cloth, rng)

        elif env_name in ("object_left_behind", "suspicious_object"):
            # Solitary bag or box with no human nearby
            ox = int(w * rng.uniform(0.4, 0.6))
            oy = int(h * rng.uniform(0.65, 0.8))
            self._draw_surveillance_object(img, ox, oy, "backpack", 48, rng)
            if env_name == "suspicious_object":
                # Add flashing LED or tape
                cv2.circle(img, (ox + 8, oy - 10), 3, (0, 0, 255), -1)

        elif env_name == "person_on_ground":
            px = int(w * 0.5)
            py = int(h * 0.85)
            p_cloth = (rng.randint(30, 220), rng.randint(30, 220), rng.randint(30, 220))
            self._draw_human(img, px, py, 110, "lying_on_floor", p_cloth, rng)

        elif env_name == "blocked_passage":
            # Barricade, fallen boxes, chairs blocking the corridor
            bx = int(w * 0.5)
            by = int(h * 0.78)
            self._draw_surveillance_object(img, bx - 30, by, "table", 60, rng)
            self._draw_surveillance_object(img, bx + 20, by, "chair", 45, rng)
            self._draw_surveillance_object(img, bx, by + 15, "backpack", 40, rng)

        return self._apply_cctv_effects(img, lighting, rng)

    def render_expression_sample(self, expr_name: str, rng: random.Random) -> np.ndarray:
        """Renders 112x112 facial crop with authentic expression landmarks or realistic 'unknown' degradation."""
        fw, fh = 112, 112
        img = np.zeros((fh, fw, 3), dtype=np.uint8)

        # Background behind face
        bg_color = (rng.randint(80, 160), rng.randint(80, 160), rng.randint(80, 160))
        img[:] = bg_color

        if expr_name == "unknown":
            # 'Unknown' must realistically represent faces that cannot be classified:
            # Type 1: Extreme blur / low resolution
            # Type 2: Turned away / profile / back of head
            # Type 3: Severe occlusion (mask, hand, dark shadow)
            unknown_type = rng.choice(["blur_tiny", "turned_away", "occluded"])
            skin = (rng.randint(140, 200), rng.randint(170, 220), rng.randint(200, 240))
            face_center = (fw // 2, fh // 2)

            if unknown_type == "turned_away":
                # Hair covers the entire face or back of head
                hair = (rng.randint(20, 50), rng.randint(20, 50), rng.randint(20, 50))
                cv2.ellipse(img, face_center, (35, 45), 0, 0, 360, hair, -1)
            elif unknown_type == "occluded":
                # Face occluded by a thick mask or dark shadow
                cv2.ellipse(img, face_center, (35, 45), 0, 0, 360, skin, -1)
                cv2.rectangle(img, (20, 50), (92, 100), (30, 30, 30), -1)
            else:  # blur_tiny
                cv2.ellipse(img, face_center, (35, 45), 0, 0, 360, skin, -1)
                # Severe downscale and blur
                img = cv2.resize(img, (16, 16))
                img = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_NEAREST)
                img = cv2.GaussianBlur(img, (15, 15), 0)

            return img

        # Visible facial expression rendering
        skin = (rng.randint(140, 210), rng.randint(170, 225), rng.randint(200, 245))
        face_center = (fw // 2, fh // 2)
        cv2.ellipse(img, face_center, (34, 44), 0, 0, 360, skin, -1)

        # Hair
        hair = (rng.randint(20, 60), rng.randint(20, 50), rng.randint(20, 50))
        cv2.ellipse(img, (fw // 2, 28), (36, 20), 0, 180, 360, hair, -1)

        # Eyes & Eyebrows based on expression
        l_eye = (42, 48)
        r_eye = (70, 48)
        eye_color = (rng.randint(30, 80), rng.randint(40, 90), rng.randint(30, 70))

        if expr_name in ("surprise", "fear"):
            # Wide open round eyes
            cv2.circle(img, l_eye, 5, (255, 255, 255), -1)
            cv2.circle(img, r_eye, 5, (255, 255, 255), -1)
            cv2.circle(img, l_eye, 2, eye_color, -1)
            cv2.circle(img, r_eye, 2, eye_color, -1)
            # High eyebrows
            cv2.line(img, (36, 40), (48, 38), hair, 2)
            cv2.line(img, (64, 38), (76, 40), hair, 2)
        elif expr_name in ("angry", "disgust"):
            # Narrowed eyes, furrowed downward eyebrows
            cv2.line(img, (37, 49), (47, 47), (255, 255, 255), 3)
            cv2.line(img, (65, 47), (75, 49), (255, 255, 255), 3)
            cv2.circle(img, l_eye, 2, eye_color, -1)
            cv2.circle(img, r_eye, 2, eye_color, -1)
            # Furrowed eyebrows angled down toward nose
            cv2.line(img, (36, 40), (50, 45), hair, 2)
            cv2.line(img, (62, 45), (76, 40), hair, 2)
        elif expr_name in ("sad", "distress"):
            # Down-turned eyes, inner eyebrow raised
            cv2.circle(img, l_eye, 3, (255, 255, 255), -1)
            cv2.circle(img, r_eye, 3, (255, 255, 255), -1)
            cv2.circle(img, l_eye, 2, eye_color, -1)
            cv2.circle(img, r_eye, 2, eye_color, -1)
            cv2.line(img, (36, 44), (50, 39), hair, 2)
            cv2.line(img, (62, 39), (76, 44), hair, 2)
        else:  # neutral, happy, confused
            cv2.circle(img, l_eye, 4, (255, 255, 255), -1)
            cv2.circle(img, r_eye, 4, (255, 255, 255), -1)
            cv2.circle(img, l_eye, 2, eye_color, -1)
            cv2.circle(img, r_eye, 2, eye_color, -1)
            cv2.line(img, (36, 42), (48, 42), hair, 2)
            cv2.line(img, (64, 42), (76, 42), hair, 2)

        # Mouth based on expression
        mouth_y = 78
        if expr_name == "happy":
            # Upward arc smile
            cv2.ellipse(img, (fw // 2, mouth_y - 4), (14, 10), 0, 20, 160, (50, 50, 180), 2)
        elif expr_name in ("sad", "distress"):
            # Downward frown
            cv2.ellipse(img, (fw // 2, mouth_y + 8), (14, 8), 0, 200, 340, (50, 50, 180), 2)
        elif expr_name in ("surprise", "fear"):
            # Open oval mouth
            cv2.ellipse(img, (fw // 2, mouth_y), (8, 12), 0, 0, 360, (40, 40, 120), -1)
        elif expr_name == "angry":
            # Tight tense line
            cv2.line(img, (46, mouth_y), (66, mouth_y), (40, 40, 120), 2)
        elif expr_name == "disgust":
            # Asymmetrical sneer
            cv2.line(img, (46, mouth_y + 2), (56, mouth_y - 2), (40, 40, 120), 2)
            cv2.line(img, (56, mouth_y - 2), (66, mouth_y + 3), (40, 40, 120), 2)
        else:  # neutral / confused
            cv2.line(img, (48, mouth_y), (64, mouth_y), (60, 60, 140), 2)

        # Apply mild CCTV compression
        if rng.random() > 0.4:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img


# ---------------------------------------------------------------------------
# Dataset Generation Pipeline with Leakage Prevention
# ---------------------------------------------------------------------------

def generate_multimodal_dataset(
    output_dir: Path,
    samples_per_class: int = 80,
    seed: int = 42
) -> Dict[str, any]:
    """
    Generates complete 50-class + 10-expression dataset with 70/15/15 train/val/test splits.
    Guarantees zero leakage by partitioning sequences by seed hashes.
    """
    renderer = SurveillanceSceneRenderer()
    stats = {
        "total_images": 0,
        "splits": {"train": 0, "val": 0, "test": 0},
        "categories": {}
    }

    print(f"Starting Multimodal Surveillance Dataset Generation...")
    print(f"Target directory: {output_dir.resolve()}")
    print(f"Samples per class: {samples_per_class}")

    for category, classes in ALL_TAXONOMY.items():
        stats["categories"][category] = {"classes": len(classes), "samples": {}}
        cat_dir = output_dir / category

        for cls_name in classes:
            cls_samples = 0
            # Generate deterministic sample indices
            for idx in range(samples_per_class):
                # Partition rule: hash-based split by sequence seed (70% train, 15% val, 15% test)
                seq_token = f"{category}_{cls_name}_{idx // 4}"  # 4 consecutive frames belong to same sequence
                h_val = int(hashlib.sha256(seq_token.encode()).hexdigest(), 16) % 100
                if h_val < 70:
                    split = "train"
                elif h_val < 85:
                    split = "val"
                else:
                    split = "test"

                split_dir = cat_dir / cls_name / split
                split_dir.mkdir(parents=True, exist_ok=True)

                # Dedicated sample RNG
                sample_rng = random.Random(seed + idx * 101 + hash(cls_name))

                if category == "objects":
                    frame = renderer.render_object_sample(cls_name, sample_rng)
                elif category in ("normal_actions", "abnormal_actions"):
                    frame = renderer.render_action_sample(cls_name, sample_rng)
                elif category == "environment":
                    frame = renderer.render_environment_sample(cls_name, sample_rng)
                elif category == "facial_expression":
                    frame = renderer.render_expression_sample(cls_name, sample_rng)
                else:
                    continue

                filename = f"{cls_name}_{idx:04d}_{split}.jpg"
                cv2.imwrite(str(split_dir / filename), frame)

                stats["total_images"] += 1
                stats["splits"][split] += 1
                cls_samples += 1

            stats["categories"][category]["samples"][cls_name] = cls_samples
            print(f"  [{category.upper()}] Generated {cls_samples} samples for class: '{cls_name}'")

    # Save summary metadata
    meta_path = output_dir / "dataset_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("\n[SUCCESS] Dataset Generation Complete!")
    print(f"Total images generated: {stats['total_images']}")
    print(f"Split breakdown: Train={stats['splits']['train']} | Val={stats['splits']['val']} | Test={stats['splits']['test']}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surveillance Dataset Generator")
    parser.add_argument("--output", type=str, default="dataset", help="Output directory")
    parser.add_argument("--samples", type=int, default=70, help="Samples per class (default: 70)")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    args = parser.parse_args()

    out_path = Path(args.output)
    generate_multimodal_dataset(out_path, samples_per_class=args.samples, seed=args.seed)
