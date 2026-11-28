"""
create_test_sequences.py — Synthetic Surveillance Video Sequence Generator

Generates high-fidelity MP4 surveillance video sequences demonstrating specific real-world scenarios:
  1. normal_walk_sit.mp4: Person walking, sitting at table, reading (Normal activity: 0-25% risk)
  2. sudden_collapse.mp4: Person standing, walking, then suddenly collapsing to floor (Distress: 80-95% risk)
  3. restricted_intrusion.mp4: Person entering restricted door and running (Intrusion/Trespassing: 80-90% risk)
  4. unattended_bag.mp4: Person leaving a backpack behind unattended (Safety Event: 65-75% risk)
  5. aggressive_altercation.mp4: Two people pushing and fighting (Abnormal violence: 85-98% risk)
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from generate_multimodal_dataset import SurveillanceSceneRenderer

def render_scenario_video(
    scenario: str,
    output_path: Path,
    num_frames: int = 120,
    fps: int = 15,
    width: int = 640,
    height: int = 480
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    renderer = SurveillanceSceneRenderer(width=width, height=height)
    rng = random.Random(1337 + hash(scenario))

    print(f"Rendering surveillance scenario: '{scenario}' ({num_frames} frames) -> {output_path.name}")

    for frame_idx in range(num_frames):
        t = frame_idx / float(num_frames)
        img = np.zeros((height, width, 3), dtype=np.uint8)

        if scenario == "normal_walk_sit":
            renderer._draw_background(img, "empty_room", "fluorescent", rng)
            # Table and chair on right
            renderer._draw_surveillance_object(img, int(width * 0.75), int(height * 0.75), "table", 120, rng)
            renderer._draw_surveillance_object(img, int(width * 0.65), int(height * 0.75), "chair", 70, rng)

            # Person walks from left to chair, then sits
            if t < 0.6:
                px = int(width * (0.15 + t * 0.8))
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 160, "walking", (180, 80, 50), rng)
            else:
                px = int(width * 0.65)
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 160, "sitting", (180, 80, 50), rng)
                # Book on table
                renderer._draw_surveillance_object(img, int(width * 0.73), int(height * 0.68), "book", 30, rng)

        elif scenario == "sudden_collapse":
            renderer._draw_background(img, "empty_room", "dim", rng)
            # Person stands, walks slowly, then collapses at t=0.5
            if t < 0.45:
                px = int(width * (0.3 + t * 0.3))
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 165, "walking", (40, 140, 180), rng)
            elif t < 0.58:
                # Mid-fall
                px = int(width * 0.45)
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 165, "falling", (40, 140, 180), rng)
            else:
                # Prone on ground
                px = int(width * 0.45)
                py = int(height * 0.85)
                renderer._draw_human(img, px, py, 165, "lying_on_floor", (40, 140, 180), rng)

        elif scenario == "restricted_intrusion":
            renderer._draw_background(img, "restricted_area", "night_ir", rng)
            # Person runs across restricted doorway
            px = int(width * (0.85 - t * 0.7))
            py = int(height * 0.84)
            renderer._draw_human(img, px, py, 160, "running", (60, 60, 60), rng)

        elif scenario == "unattended_bag":
            renderer._draw_background(img, "empty_room", "daylight", rng)
            bag_x, bag_y = int(width * 0.5), int(height * 0.78)

            if t < 0.4:
                # Person walks in carrying bag
                px = int(width * (0.2 + t * 0.75))
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 160, "walking", (120, 160, 50), rng)
                renderer._draw_surveillance_object(img, px + 25, py - 50, "backpack", 45, rng)
            elif t < 0.55:
                # Person places bag down
                px = bag_x - 20
                py = int(height * 0.82)
                renderer._draw_human(img, px, py, 160, "standing", (120, 160, 50), rng)
                renderer._draw_surveillance_object(img, bag_x, bag_y, "backpack", 45, rng)
            else:
                # Person walks away, leaving bag alone
                px = int(bag_x - 20 - (t - 0.55) * width * 0.7)
                py = int(height * 0.82)
                if px > -50:
                    renderer._draw_human(img, px, py, 160, "walking", (120, 160, 50), rng)
                renderer._draw_surveillance_object(img, bag_x, bag_y, "backpack", 45, rng)

        elif scenario == "aggressive_altercation":
            renderer._draw_background(img, "near_door", "fluorescent", rng)
            cx = int(width * 0.5)
            cy = int(height * 0.82)
            if t < 0.3:
                # Talking / facing each other
                renderer._draw_human(img, cx - 40, cy, 160, "standing", (50, 80, 180), rng)
                renderer._draw_human(img, cx + 40, cy, 160, "standing", (180, 60, 60), rng)
            else:
                # Hitting / fighting
                renderer._draw_human(img, cx - 25, cy, 160, "fighting", (50, 80, 180), rng)
                renderer._draw_human(img, cx + 25, cy, 160, "fighting", (180, 60, 60), rng)

        frame = renderer._apply_cctv_effects(img, "daylight" if scenario != "restricted_intrusion" else "night_ir", rng)
        writer.write(frame)

    writer.release()
    print(f"  [SAVED] {output_path}")

def generate_all_test_sequences(output_dir: Path):
    scenarios = [
        "normal_walk_sit",
        "sudden_collapse",
        "restricted_intrusion",
        "unattended_bag",
        "aggressive_altercation"
    ]
    for sc in scenarios:
        render_scenario_video(sc, output_dir / f"{sc}.mp4")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surveillance Test Video Generator")
    parser.add_argument("--output", type=str, default="test_sequences", help="Output directory")
    args = parser.parse_args()

    generate_all_test_sequences(Path(args.output))
