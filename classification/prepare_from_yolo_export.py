#!/usr/bin/env python3
"""
prepare_from_yolo_export.py — Turn a Roboflow "YOLOv8" export (images/ +
labels/ with normalized bbox .txt files, plus a data.yaml naming the
classes) into cropped classification images under this project's
dataset/train|val|test/<class>/ folders.

Why this exists: Roboflow Universe datasets are usually distributed as
OBJECT DETECTION data (image + bounding boxes), but this project's
classifier (classification/train_classifier.py) trains on CROPPED,
single-object images sorted into class folders — that's what
dataset/DATA_SOURCES.md already recommends ("export as classification
crops"). This script does that cropping step automatically instead of
you doing it by hand in an image editor.

Usage
-----
1. On Roboflow Universe, open the dataset you want, hit "Download
   Dataset", and choose the "YOLOv8" (or "YOLOv5 PyTorch") export
   format, then "download zip to computer". You'll get a .zip with:
       data.yaml
       train/images/*.jpg  train/labels/*.txt
       valid/images/*.jpg  valid/labels/*.txt
       test/images/*.jpg   test/labels/*.txt   (test/ is optional)

2. Unzip it somewhere, e.g. ~/Downloads/knife-dataset/

3. Map the export's class names to YOUR project's class names (they
   often won't match exactly — e.g. Roboflow might call it "Knife"
   while your dataset/classes.txt says "knife", or "baseball-bat" vs
   "baseball_bat"). Edit CLASS_MAP below, or pass --map on the CLI.

4. Run:
       python classification/prepare_from_yolo_export.py \\
           --src ~/Downloads/knife-dataset \\
           --map knife=knife --map "baseball-bat=baseball_bat"

   This appends cropped images into dataset/train/knife/,
   dataset/val/knife/, dataset/test/knife/ (matching the export's own
   train/valid/test split), named to avoid overwriting anything already
   there.

5. Repeat for each Roboflow dataset/class you download (a separate
   Universe project per weapon type is normal — there's rarely one
   dataset with all 9 of your classes together).

6. When done with everything you're adding, validate + train:
       python classification/check_classification_dataset.py
       python classification/train_classifier.py

Notes / limits
--------------
- This only crops what's inside each labeled bounding box (with a small
  margin) — it does not do any other augmentation.
- It skips any label whose class isn't in --map (so you don't
  accidentally pull in irrelevant classes from a multi-class dataset).
- Check the dataset's license on its Roboflow Universe page before
  using it — most are CC BY 4.0 (free to use with attribution) but a
  few are more restrictive. This script doesn't check that for you.
- You are responsible for confirming the images don't include anything
  you don't have the right to use (e.g. identifiable people without
  consent) — this is a plain cropping tool, not a licensing or safety
  filter.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    print("Missing dependency. Run: pip install pillow --break-system-packages")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "dataset"

# Roboflow's exported split folder is usually "valid", this project's is "val".
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}

# Default margin added around each bbox before cropping, as a fraction of
# the box's own width/height (a little context around the object tends to
# help classification more than a razor-tight crop).
MARGIN = 0.12


def parse_class_map(pairs: list[str]) -> dict[str, str]:
    out = {}
    for p in pairs:
        if "=" not in p:
            raise SystemExit(f"--map entries must look like roboflow_name=your_class_name, got: {p!r}")
        src, dst = p.split("=", 1)
        out[src.strip().lower()] = dst.strip().lower()
    return out


def load_roboflow_classes(data_yaml: Path) -> list[str]:
    """Minimal data.yaml 'names:' parser — avoids requiring pyyaml."""
    names: list[str] = []
    in_names = False
    for line in data_yaml.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            # Could be inline list: names: ['a', 'b'] or a block list below.
            rest = stripped[len("names:"):].strip()
            if rest.startswith("["):
                items = rest.strip("[]").split(",")
                names = [it.strip().strip("'\"") for it in items if it.strip()]
                return names
            in_names = True
            continue
        if in_names:
            if stripped.startswith("- "):
                names.append(stripped[2:].strip().strip("'\""))
                continue
            else:
                break
    return names


def crop_with_margin(img: Image.Image, cx, cy, w, h, margin: float):
    iw, ih = img.size
    x1 = (cx - w / 2) * iw
    y1 = (cy - h / 2) * ih
    x2 = (cx + w / 2) * iw
    y2 = (cy + h / 2) * ih
    mx, my = w * iw * margin, h * ih * margin
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(iw, x2 + mx), min(ih, y2 + my)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img.crop((int(x1), int(y1), int(x2), int(y2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Path to the unzipped Roboflow YOLO export")
    ap.add_argument("--map", action="append", default=[], metavar="roboflow_name=your_class_name",
                     help="Repeatable. Only classes you map are imported.")
    ap.add_argument("--margin", type=float, default=MARGIN, help=f"Crop margin fraction (default {MARGIN})")
    ap.add_argument("--dry-run", action="store_true", help="Report counts without writing any files")
    args = ap.parse_args()

    src = Path(args.src).expanduser().resolve()
    data_yaml = src / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"No data.yaml found at {data_yaml} — is --src the unzipped export root?")

    class_map = parse_class_map(args.map)
    if not class_map:
        raise SystemExit("Pass at least one --map roboflow_name=your_class_name")

    rf_classes = load_roboflow_classes(data_yaml)
    if not rf_classes:
        raise SystemExit("Could not read class names from data.yaml — check the file manually.")
    print(f"Roboflow classes in this export: {rf_classes}")

    id_to_dst = {}
    for idx, name in enumerate(rf_classes):
        dst = class_map.get(name.strip().lower())
        if dst:
            id_to_dst[idx] = dst
    if not id_to_dst:
        raise SystemExit(
            f"None of your --map names matched this export's classes ({rf_classes}). "
            "Check spelling/case."
        )
    print(f"Importing: {id_to_dst}")

    counts = {}
    for rf_split, our_split in SPLIT_MAP.items():
        img_dir = src / rf_split / "images"
        lbl_dir = src / rf_split / "labels"
        if not img_dir.exists():
            continue
        label_files = sorted(lbl_dir.glob("*.txt"))
        for lbl_path in label_files:
            img_path = None
            for ext in (".jpg", ".jpeg", ".png"):
                cand = img_dir / (lbl_path.stem + ext)
                if cand.exists():
                    img_path = cand
                    break
            if img_path is None:
                continue

            try:
                lines = lbl_path.read_text().strip().splitlines()
            except Exception:
                continue
            if not lines:
                continue

            img = None
            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id not in id_to_dst:
                    continue
                dst_class = id_to_dst[cls_id]
                cx, cy, w, h = map(float, parts[1:5])

                if img is None:
                    try:
                        img = Image.open(img_path).convert("RGB")
                    except Exception as e:
                        print(f"  skip (unreadable image): {img_path.name}: {e}")
                        break

                crop = crop_with_margin(img, cx, cy, w, h, args.margin)
                if crop is None:
                    continue

                out_dir = DATASET_DIR / our_split / dst_class
                counts[dst_class] = counts.get(dst_class, 0) + 1
                if args.dry_run:
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"rf_{lbl_path.stem}_{i}_{uuid.uuid4().hex[:6]}.jpg"
                crop.save(out_dir / out_name, quality=92)

    print("\nDone. Crops per class:")
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n}")
    if args.dry_run:
        print("\n(--dry-run: nothing was written)")
    else:
        print(f"\nWritten into: {DATASET_DIR}/<split>/<class>/")
        print("Next: python classification/check_classification_dataset.py")


if __name__ == "__main__":
    main()
