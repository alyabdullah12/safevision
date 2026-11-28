import os
import sys
import zipfile
import hashlib
import shutil
from collections import defaultdict
from pathlib import Path

ZIP_PATH = r"C:\Users\DELL\Downloads\SafeVision_prepared_FACE_DATASET.zip"
TARGET_DATASET_DIR = Path(r"e:\New folder (6)\SafeVision\dataset\fer_dataset")
SPLITS_DIR = Path(r"e:\New folder (6)\SafeVision\dataset\splits")

def extract_dataset():
    print(f"Extracting face expression dataset from {ZIP_PATH}...")
    TARGET_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    
    prefix = "SafeVision/face_expression_dataset/"
    extracted_count = 0
    
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        for member in z.infolist():
            if member.filename.startswith(prefix) and not member.is_dir():
                rel_path = member.filename[len(prefix):]
                # rel_path looks like: "train/happy/happy_0000.jpg" or "val/neutral/11689.jpg"
                dest_file = TARGET_DATASET_DIR / rel_path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(dest_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_count += 1
                if extracted_count % 5000 == 0:
                    print(f"  Extracted {extracted_count} images...")

    print(f"Extraction complete! Extracted {extracted_count} images into {TARGET_DATASET_DIR}")
    return extracted_count

def inspect_and_clean():
    print("\n--- Inspecting Extracted Dataset ---")
    
    total_images = 0
    corrupted_files = []
    class_images = defaultdict(list)
    hash_to_files = defaultdict(list)
    image_shapes = defaultdict(int)
    formats = defaultdict(int)
    
    for split_dir in ["train", "val"]:
        cur_split_path = TARGET_DATASET_DIR / split_dir
        if not cur_split_path.exists():
            continue
        for class_dir in sorted(cur_split_path.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            for img_file in class_dir.iterdir():
                if not img_file.is_file():
                    continue
                total_images += 1
                
                # Check file size
                sz = img_file.stat().st_size
                if sz == 0:
                    corrupted_files.append((str(img_file), "0 byte file"))
                    continue
                
                # Read bytes and compute hash
                try:
                    with open(img_file, "rb") as f:
                        data = f.read()
                    
                    # Detect format & dims via JPEG markers
                    if data.startswith(b"\xff\xd8\xff"):
                        fmt = "JPEG"
                        h, w, c = 0, 0, 0
                        for i in range(len(data)-8):
                            if data[i] == 0xFF and data[i+1] in (0xC0, 0xC1, 0xC2):
                                import struct
                                h, w = struct.unpack(">HH", data[i+5:i+9])
                                c = data[i+9]
                                break
                        shape_key = f"{w}x{h} (channels: {c})"
                    elif data.startswith(b"\x89PNG"):
                        fmt = "PNG"
                        shape_key = "PNG"
                    else:
                        fmt = "UNKNOWN"
                        shape_key = "UNKNOWN"
                        
                    formats[fmt] += 1
                    image_shapes[shape_key] += 1
                    
                    md5_hash = hashlib.md5(data).hexdigest()
                    hash_to_files[md5_hash].append((class_name, str(img_file)))
                    class_images[class_name].append((str(img_file), md5_hash, split_dir))
                    
                except Exception as e:
                    corrupted_files.append((str(img_file), str(e)))

    # Remove/quarantine corrupted files if any
    for bad_file, reason in corrupted_files:
        print(f"Removing corrupted file: {bad_file} (reason: {reason})")
        os.remove(bad_file)
        
    print(f"Total scanned images: {total_images}")
    print(f"Corrupted files: {len(corrupted_files)}")
    print(f"Detected classes: {sorted(class_images.keys())}")
    for c in sorted(class_images.keys()):
        print(f"  Class '{c}': {len(class_images[c])} images")
    print(f"Formats: {dict(formats)}")
    print(f"Image shapes: {dict(image_shapes)}")
    
    # Analyze duplicates
    dup_groups = {h: flist for h, flist in hash_to_files.items() if len(flist) > 1}
    print(f"Duplicate hash groups: {len(dup_groups)}")
    
    return class_images, hash_to_files

def create_leakage_free_splits(class_images, hash_to_files, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10):
    print("\n--- Creating Leakage-Free Train / Val / Test Splits ---")
    import random
    random.seed(42)
    
    # We want zero duplicate hash leakage across splits.
    # Group images by unique content hash
    unique_hashes = list(hash_to_files.keys())
    random.shuffle(unique_hashes)
    
    # Group hashes by majority class
    class_to_hashes = defaultdict(list)
    for h in unique_hashes:
        files = hash_to_files[h]
        # class is the first file's class
        cls = files[0][0]
        class_to_hashes[cls].append(h)
        
    train_files = []
    val_files = []
    test_files = []
    
    split_class_counts = {
        "train": defaultdict(int),
        "val": defaultdict(int),
        "test": defaultdict(int)
    }
    
    train_hashes = set()
    val_hashes = set()
    test_hashes = set()
    
    for cls, hashes in class_to_hashes.items():
        n = len(hashes)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val
        
        cls_train_hashes = hashes[:n_train]
        cls_val_hashes = hashes[n_train:n_train+n_val]
        cls_test_hashes = hashes[n_train+n_val:]
        
        for h in cls_train_hashes:
            train_hashes.add(h)
            for _, fpath in hash_to_files[h]:
                train_files.append((fpath, cls))
                split_class_counts["train"][cls] += 1
                
        for h in cls_val_hashes:
            val_hashes.add(h)
            for _, fpath in hash_to_files[h]:
                val_files.append((fpath, cls))
                split_class_counts["val"][cls] += 1
                
        for h in cls_test_hashes:
            test_hashes.add(h)
            for _, fpath in hash_to_files[h]:
                test_files.append((fpath, cls))
                split_class_counts["test"][cls] += 1

    # Verify ZERO leakage
    leakage_train_val = train_hashes.intersection(val_hashes)
    leakage_train_test = train_hashes.intersection(test_hashes)
    leakage_val_test = val_hashes.intersection(test_hashes)
    
    assert len(leakage_train_val) == 0, f"Leakage between train and val: {len(leakage_train_val)}"
    assert len(leakage_train_test) == 0, f"Leakage between train and test: {len(leakage_train_test)}"
    assert len(leakage_val_test) == 0, f"Leakage between val and test: {len(leakage_val_test)}"
    print("VERIFIED: 0 hash overlaps across train, val, and test splits!")
    
    print(f"\nFinal Split Summary:")
    print(f"  TRAIN: {len(train_files)} images ({len(train_files)/(len(train_files)+len(val_files)+len(test_files))*100:.1f}%)")
    print(f"  VAL:   {len(val_files)} images ({len(val_files)/(len(train_files)+len(val_files)+len(test_files))*100:.1f}%)")
    print(f"  TEST:  {len(test_files)} images ({len(test_files)/(len(train_files)+len(val_files)+len(test_files))*100:.1f}%)")
    
    # Save split manifests
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for s_name, s_list in [("train.txt", train_files), ("val.txt", val_files), ("test.txt", test_files)]:
        with open(SPLITS_DIR / s_name, "w", encoding="utf-8") as f:
            for p, c in s_list:
                f.write(f"{p}\t{c}\n")
    print(f"Saved split manifest files to {SPLITS_DIR}")
    
    # Save dataset report
    os.makedirs(r"e:\New folder (6)\SafeVision\results", exist_ok=True)
    report_path = Path(r"e:\New folder (6)\SafeVision\results\dataset_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("FACE EXPRESSION DATASET INSPECTION & SPLIT REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Source: Real Facial Expression Dataset (FER-2013 derived)\n")
        f.write(f"Total images: {len(train_files) + len(val_files) + len(test_files)}\n")
        f.write(f"Total classes: {len(split_class_counts['train'])}\n")
        f.write(f"Classes: {sorted(split_class_counts['train'].keys())}\n\n")
        f.write("Class Breakdown across Splits:\n")
        f.write(f"{'Class':<12} | {'Train':<8} | {'Val':<8} | {'Test':<8} | {'Total':<8}\n")
        f.write("-" * 52 + "\n")
        for c in sorted(split_class_counts['train'].keys()):
            tr = split_class_counts['train'][c]
            va = split_class_counts['val'][c]
            te = split_class_counts['test'][c]
            tot = tr + va + te
            f.write(f"{c:<12} | {tr:<8} | {va:<8} | {te:<8} | {tot:<8}\n")
        f.write("-" * 52 + "\n")
        f.write(f"{'TOTAL':<12} | {len(train_files):<8} | {len(val_files):<8} | {len(test_files):<8} | {len(train_files)+len(val_files)+len(test_files):<8}\n\n")
        f.write("Data Leakage Verification: ZERO duplicate hashes between splits (PASS)\n")
    print(f"Generated comprehensive report at {report_path}")

if __name__ == "__main__":
    extract_dataset()
    class_images, hash_to_files = inspect_and_clean()
    create_leakage_free_splits(class_images, hash_to_files)
