#!/usr/bin/env python3
"""
predict_classifier.py — Single-image inference for SafeVision classifier.

Usage:
  python classification/predict_classifier.py path/to/image.jpg
  python classification/predict_classifier.py path/to/image.jpg --threshold 0.75
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HARMFUL = {
    "handgun", "rifle", "shotgun", "knife", "machete", "axe",
    "scissors", "baseball_bat", "metal_rod",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to image")
    parser.add_argument("--model", default=str(ROOT / "models" / "classifier_best.pt"))
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.70,
                        help="Min confidence for potential safety alert")
    args = parser.parse_args()

    img = Path(args.image)
    model_path = Path(args.model)
    if not img.exists():
        print(f"ERROR: image not found: {img}")
        sys.exit(1)
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}")
        print("Train first or place weights at models/classifier_best.pt")
        sys.exit(1)

    from ultralytics import YOLO
    model = YOLO(str(model_path))
    r = model.predict(str(img), imgsz=args.imgsz, verbose=False)[0]

    if r.probs is None:
        print("No classification probabilities returned.")
        sys.exit(1)

    top1 = int(r.probs.top1)
    conf = float(r.probs.top1conf)
    name = r.names.get(top1, str(top1))
    top5_ids = r.probs.top5
    top5_conf = r.probs.top5conf.tolist() if hasattr(r.probs.top5conf, "tolist") else list(r.probs.top5conf)

    print(f"Prediction: {name}")
    print(f"Confidence: {conf * 100:.1f}%")
    print("Top 3:")
    for i, (tid, tc) in enumerate(zip(top5_ids[:3], top5_conf[:3]), 1):
        n = r.names.get(int(tid), str(tid))
        print(f"  {i}. {n}: {float(tc) * 100:.1f}%")

    if name in HARMFUL and conf >= args.threshold:
        print()
        print("Potential Safety Alert:")
        print(f'  "Possible {name.replace("_", " ")} detected"')
        print(f"  Confidence: {conf * 100:.1f}%")
        print("  HUMAN VERIFICATION REQUIRED — not proof of an incident.")
    elif name in HARMFUL:
        print(f"\n(Note: {name} is a harmful class but confidence {conf*100:.1f}% < threshold {args.threshold*100:.0f}%)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
