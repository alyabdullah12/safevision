#!/usr/bin/env python3
"""
evaluate_classifier.py — Evaluate trained classifier on dataset/test.
Reports accuracy, precision, recall, F1, and saves a confusion matrix plot.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models" / "classifier_best.pt"))
    parser.add_argument("--data", default=str(ROOT / "dataset" / "test"))
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--out", default=str(ROOT / "models" / "eval_report.json"))
    args = parser.parse_args()

    model_path = Path(args.model)
    data = Path(args.data)
    if not model_path.exists():
        print(f"ERROR: model not found: {model_path}")
        print("Train first: python classification/train_classifier.py")
        sys.exit(1)
    if not data.is_dir():
        print(f"ERROR: test dir not found: {data}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
        import numpy as np
    except ImportError as e:
        print("Missing dependency:", e)
        sys.exit(1)

    model = YOLO(str(model_path))
    # Ultralytics val on folder structure
    # Prefer parent dataset with test split if available
    parent = data.parent
    if (parent / "test").is_dir() and (parent / "train").is_dir():
        metrics = model.val(data=str(parent), split="test", imgsz=args.imgsz, plots=True)
    else:
        metrics = model.val(data=str(data), imgsz=args.imgsz, plots=True)

    report = {"model": str(model_path), "data": str(data)}
    try:
        # top1 / top5 if available
        if hasattr(metrics, "top1"):
            report["top1_accuracy"] = float(metrics.top1)
        if hasattr(metrics, "top5"):
            report["top5_accuracy"] = float(metrics.top5)
        if hasattr(metrics, "results_dict"):
            report["results"] = {k: float(v) if isinstance(v, (int, float)) else str(v)
                                 for k, v in metrics.results_dict.items()}
    except Exception as e:
        report["note"] = f"partial metrics: {e}"

    # Manual per-image evaluation for precision/recall/F1 if needed
    class_dirs = sorted([d for d in data.iterdir() if d.is_dir()])
    y_true, y_pred = [], []
    names = []
    for d in class_dirs:
        names.append(d.name)
    name_to_id = {n: i for i, n in enumerate(names)}

    for d in class_dirs:
        for img in d.iterdir():
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            try:
                r = model.predict(str(img), imgsz=args.imgsz, verbose=False)[0]
                if r.probs is not None:
                    pred_id = int(r.probs.top1)
                    pred_name = r.names.get(pred_id, str(pred_id))
                else:
                    pred_name = "unknown"
                y_true.append(d.name)
                y_pred.append(pred_name)
            except Exception:
                continue

    if y_true:
        labels = sorted(set(y_true) | set(y_pred))
        # confusion
        cm = {a: {b: 0 for b in labels} for a in labels}
        for t, p in zip(y_true, y_pred):
            cm[t][p] += 1
        # per-class P/R/F1
        per_class = {}
        for lab in labels:
            tp = cm[lab][lab]
            fp = sum(cm[o][lab] for o in labels if o != lab)
            fn = sum(cm[lab][o] for o in labels if o != lab)
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class[lab] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "support": sum(cm[lab].values())}
        acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
        report["manual_accuracy"] = round(acc, 4)
        report["n_test"] = len(y_true)
        report["per_class"] = per_class
        macro_f1 = sum(v["f1"] for v in per_class.values()) / max(len(per_class), 1)
        report["macro_f1"] = round(macro_f1, 4)
        print(f"Test accuracy: {acc:.4f}  |  macro F1: {macro_f1:.4f}  |  n={len(y_true)}")
        for lab, v in sorted(per_class.items(), key=lambda x: -x[1]["support"])[:15]:
            print(f"  {lab:<18} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} n={v['support']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
