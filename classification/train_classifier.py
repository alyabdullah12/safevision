#!/usr/bin/env python3
"""
train_classifier.py — Train a lightweight YOLO classification model
for SafeVision Monitor harmful vs everyday object classes.

Uses Ultralytics YOLO classification (yolo11n-cls by default) — CPU-friendly
and consistent with the existing detection stack.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DS = ROOT / "dataset"
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Train SafeVision object classifier")
    parser.add_argument("--data", default=str(DS), help="Dataset root (train/val folders)")
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Base YOLO-cls model")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="", help="cpu / 0 / mps — auto if empty")
    parser.add_argument("--project", default=str(OUT / "cls_runs"))
    parser.add_argument("--name", default="safevision_cls")
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    data = Path(args.data)
    train_dir = data / "train"
    if not train_dir.is_dir():
        print(f"ERROR: {train_dir} not found")
        sys.exit(1)

    # Count images
    n_train = sum(1 for _ in train_dir.rglob("*") if _.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if n_train < 10:
        print(f"ERROR: only {n_train} training images. Populate dataset/ first.")
        print("See classification/DATA_SOURCES.md and run check_classification_dataset.py")
        sys.exit(1)

    classes_file = data / "classes.txt"
    if classes_file.exists():
        names = [l.strip().split(None, 1)[-1] for l in classes_file.read_text().splitlines() if l.strip()]
        print(f"Classes ({len(names)}): {', '.join(names[:8])}...")
    else:
        names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
        print(f"Classes from folders: {len(names)}")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. pip install ultralytics")
        sys.exit(1)

    device = args.device or None
    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(f"Training on {data} | epochs={args.epochs} imgsz={args.imgsz} batch={args.batch}")
    results = model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=args.patience,
        device=device,
        exist_ok=True,
        pretrained=True,
        plots=True,
        save=True,
        val=True,
    )

    # Copy best weights to models/classifier_best.pt
    run_dir = Path(args.project) / args.name
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    dest = OUT / "classifier_best.pt"
    if best.exists():
        import shutil
        shutil.copy2(best, dest)
        print(f"Best model saved -> {dest}")
    elif last.exists():
        import shutil
        shutil.copy2(last, dest)
        print(f"Last model saved -> {dest}")
    else:
        print("WARNING: could not locate best.pt — check runs folder")

    # Save class list next to model
    meta = {
        "classes": names,
        "model": str(dest),
        "imgsz": args.imgsz,
        "base": args.model,
    }
    with open(OUT / "classifier_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Training complete.")
    print("Next: python classification/evaluate_classifier.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
