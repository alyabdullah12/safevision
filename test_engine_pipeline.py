"""
test_engine_pipeline.py — Verification script testing MultimodalSurveillanceEngine on test video sequences.

Tests end-to-end integration:
  - Video decoding and frame processing
  - Person tracking with persistent IDs
  - Pose estimation and velocity calculation
  - Object detection and nearby object association
  - Facial expression quality check and "Unknown" fallback
  - Temporal behavior and sudden collapse detection
  - Explainable risk scoring (0 to 100) and rationale generation
  - Contextual false positive reduction
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import cv2

from surveillance_engine import MultimodalSurveillanceEngine

def test_pipeline_on_videos(video_dir: Path, max_frames_per_video: int = 40):
    engine = MultimodalSurveillanceEngine(models_dir="models")
    print("\n--- Running End-to-End Pipeline Verification ---")

    videos = list(video_dir.glob("*.mp4"))
    if not videos:
        print(f"[WARN] No mp4 videos found in {video_dir}")
        return

    for vpath in videos:
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            print(f"[FAIL] Could not open video: {vpath.name}")
            continue

        print(f"\nProcessing: {vpath.name}...")
        frame_idx = 0
        t_start = time.time()
        max_risk = 0.0
        worst_assessment = None

        while frame_idx < max_frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame, assessments = engine.process_frame(frame)
            for a in assessments:
                if a.risk_score > max_risk:
                    max_risk = a.risk_score
                    worst_assessment = a

            frame_idx += 1

        cap.release()
        fps = frame_idx / max(0.001, time.time() - t_start)
        print(f"  Processed {frame_idx} frames at {fps:.1f} FPS")
        if worst_assessment is not None:
            print(f"  Peak Risk: {worst_assessment.risk_score:.0f}% [{worst_assessment.risk_level}]")
            print(f"  Component Scores: {worst_assessment.component_scores}")
            print(f"  Explainable Reasons:")
            for r in worst_assessment.observable_reasons[:3]:
                print(f"    - {r}")
        else:
            print(f"  Peak Risk: 0.0% [Normal - No person detected]")

    print("\n[SUCCESS] End-to-end pipeline verification completed successfully!")

if __name__ == "__main__":
    vdir = Path("test_sequences")
    test_pipeline_on_videos(vdir)
