#!/usr/bin/env python3
"""
check_classification_dataset.py — Validate the classification dataset.

Checks: missing classes, empty folders, corrupted images, invalid formats,
class imbalance, basic dimension stats, and simple hash-based leakage hints.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset"
SPLITS = ("train", "val", "test")
VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_classes():
    classes_file = DS / "classes.txt"
    if not classes_file.exists():
        print("ERROR: dataset/classes.txt missing")
        sys.exit(1)
    names = []
    for line in classes_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        names.append(parts[1] if len(parts) > 1 else parts[0])
    return names


def file_hash(path: Path, chunk=65536) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    classes = load_classes()
    print("=" * 60)
    print(" SafeVision Classification Dataset Report")
    print("=" * 60)
    print(f"Expected classes: {len(classes)}")
    print(f"Dataset root: {DS}")

    counts = {s: defaultdict(int) for s in SPLITS}
    hashes = {s: defaultdict(list) for s in SPLITS}
    dims = []
    corrupt = []
    invalid = []
    empty_folders = []
    missing_folders = []

    for split in SPLITS:
        split_dir = DS / split
        if not split_dir.is_dir():
            print(f"MISSING split folder: {split}")
            continue
        for cls in classes:
            folder = split_dir / cls
            if not folder.is_dir():
                missing_folders.append(f"{split}/{cls}")
                continue
            files = [p for p in folder.iterdir() if p.is_file()]
            if not files:
                empty_folders.append(f"{split}/{cls}")
            for p in files:
                if p.suffix.lower() not in VALID_EXT:
                    invalid.append(str(p.relative_to(DS)))
                    continue
                try:
                    if Image is not None:
                        with Image.open(p) as im:
                            im.verify()
                        with Image.open(p) as im:
                            dims.append(im.size)
                    counts[split][cls] += 1
                    hashes[split][cls].append((file_hash(p), str(p.relative_to(DS))))
                except Exception as e:
                    corrupt.append(f"{p.relative_to(DS)} ({e})")

    print("\n--- Images per class ---")
    print(f"{'class':<18} {'train':>7} {'val':>7} {'test':>7} {'total':>7}")
    totals = defaultdict(int)
    for cls in classes:
        t = counts["train"][cls]
        v = counts["val"][cls]
        te = counts["test"][cls]
        totals[cls] = t + v + te
        print(f"{cls:<18} {t:7d} {v:7d} {te:7d} {t+v+te:7d}")

    grand = sum(totals.values())
    print(f"\nGrand total images: {grand}")

    if missing_folders:
        print(f"\nMissing folders ({len(missing_folders)}):")
        for m in missing_folders[:20]:
            print("  -", m)
    if empty_folders:
        print(f"\nEmpty class folders ({len(empty_folders)}):")
        for e in empty_folders[:30]:
            print("  -", e)
        if len(empty_folders) > 30:
            print(f"  ... +{len(empty_folders)-30} more")
    if corrupt:
        print(f"\nCorrupted images ({len(corrupt)}):")
        for c in corrupt[:15]:
            print("  -", c)
    if invalid:
        print(f"\nInvalid extensions ({len(invalid)}):")
        for i in invalid[:10]:
            print("  -", i)

    # Simple imbalance check
    nonzero = [n for n in totals.values() if n > 0]
    if nonzero:
        mx, mn = max(nonzero), min(nonzero)
        print(f"\nClass imbalance (non-empty): max={mx}, min={mn}, ratio={mx/max(mn,1):.1f}x")
        if mx > 10 * max(mn, 1):
            print("  WARNING: severe imbalance — consider resampling or more data for rare classes.")

    if dims:
        ws = [d[0] for d in dims]
        hs = [d[1] for d in dims]
        print(f"\nImage sizes: min={min(ws)}x{min(hs)}, max={max(ws)}x{max(hs)}, n={len(dims)}")

    # Cross-split hash leakage (identical files)
    leak = 0
    train_h = {h for cls in hashes["train"] for h, _ in hashes["train"][cls]}
    for split in ("val", "test"):
        for cls in hashes[split]:
            for h, path in hashes[split][cls]:
                if h in train_h:
                    leak += 1
                    if leak <= 5:
                        print(f"LEAKAGE: {path} also in train (same MD5)")
    if leak:
        print(f"WARNING: {leak} possible train leakage cases (identical files).")
    else:
        print("\nNo identical-file leakage detected between train and val/test.")

    if grand == 0:
        print("\n*** Dataset is empty. Populate folders before training. ***")
        print("See classification/DATA_SOURCES.md")
        return 1
    print("\nReport complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
