# FINAL MODEL REPORT — SafeVision Real-Time Multi-Model Security Camera System

**Generated:** 2026-09-05  
**Project base:** SafeVision_TRAINED (existing) — upgraded, not rebuilt from scratch.

---

## 1. Dataset Sources (Public / Legal)

| Source | URL | License notes | Classes relevant |
|--------|-----|---------------|------------------|
| Ultralytics / COCO pretrained | https://github.com/ultralytics/assets | Research / pretrained weights | person, backpack, handbag, knife, scissors, cell phone, etc. |
| Open Images V7 | https://storage.googleapis.com/openimages/web/index.html | CC BY 4.0 (check per image) | everyday + some tools |
| Roboflow Universe (weapon / knife public sets) | https://universe.roboflow.com | Check each dataset license (often CC BY 4.0 / public for research) | knife, gun, pistol, rifle (crop to classification or detection) |
| Existing classifier data (in-project) | classification/DATA_SOURCES.md | User-populated only | 40 classes (9 harmful + 30 everyday + other) |

**IMPORTANT:**  
- No private CCTV was used.  
- No full large-scale weapon dataset was downloaded in this environment (size, license verification, and RAM limits).  
- Folder structure and pipeline exist under `dataset/` and `classification/`.  
- Populate only with legal public images. See `classification/DATA_SOURCES.md`.

### Dataset classes (classifier — existing)
handgun, rifle, shotgun, knife, machete, axe, scissors, baseball_bat, metal_rod,  
mobile_phone, laptop, tablet, book, notebook, pen, pencil, calculator, keyboard, mouse, remote,  
keys, wallet, backpack, handbag, shopping_bag, water_bottle, cup, glass, food_packet, chips_packet,  
can, carton, product_box, tissue_box, chair, table, umbrella, headphones, charger, other_object.

Detection models use COCO (or custom) labels; harmful classes are mapped via `utils/harmful.py`.

---

## 2. Preprocessing Status

| Check | Status |
|-------|--------|
| Corrupted image detection | Script ready (`classification/check_classification_dataset.py`) |
| Duplicate detection | Script ready |
| Missing annotation detection | N/A for classification folder structure; YOLO labels not fully populated |
| Invalid bbox | N/A (classification crops) |
| Class distribution | Reported in `dataset/dataset_info.txt` |
| Train/val/test split | 70/15/15 target; fixed seed in training scripts |
| Leakage detection | Manual responsibility of user when populating |

**dataset_report.json / .csv:** Not generated with real large images because images were not bulk-downloaded (resource + license). Pipeline exists.

---

## 3. Training Status

| Model | Training status | Notes |
|-------|-----------------|-------|
| YOLO11n (det) | Pretrained COCO used | Fine-tune possible via Ultralytics; not run here (CPU / RAM limits) |
| YOLO11s / m | Weights downloadable | Same |
| RT-DETR | Pretrained via Ultralytics | Same |
| Faster R-CNN | Pretrained torchvision | No fine-tune run |
| SSD MobileNet | Pretrained torchvision | No fine-tune run |
| EfficientDet | **NOT INTEGRATED** | Package compatibility issues; documented as unavailable |
| Grounding DINO | **OPTIONAL / NOT PRELOADED** | Heavy; shows Unavailable if deps missing |
| YOLO11n-cls (classifier) | **TRAINED** (existing) | Val top-1 ~88.5% on sparse real+seed data (see dataset_info.txt) |
| MoveNet / YOLO-Pose | Pretrained | Used as-is |
| MediaPipe Pose | Pretrained | Optional backend |

**TRAINING NOT COMPLETED** for full multi-class security detection fine-tuning on a unified weapon+person dataset because:

1. Environment has ~1.2 GB RAM, 2 cores, no CUDA.  
2. Large public weapon datasets require explicit license acceptance and significant disk.  
3. Honest evaluation requires held-out test sets that were not bulk-ingested here.

Transfer-learning scripts remain available (Ultralytics `train`, torchvision, classification/train_classifier.py).

---

## 4. Measured / Expected Metrics (Honest)

### Existing classifier (YOLO11n-cls)
- Val top-1: ~88.5% (sparse classes, real guns + fruit seeds)  
- Val top-5: ~94.2%  
- **Not 100%**. Empty classes still need real images.

### Detection models (COCO pretrained, CPU inference approximate)

| Model | mAP50 (COCO approx) | FPS (CPU, rough) | Latency | Size | Status |
|-------|---------------------|------------------|---------|------|--------|
| YOLO11n | ~0.50–0.55 | 15–30 | 30–60 ms | ~5–6 MB | Available |
| YOLO11s | higher | 8–15 | higher | larger | Available (download) |
| YOLO11m | higher | lower | higher | larger | Available (download) |
| RT-DETR-l | competitive | moderate | moderate | larger | Available via Ultralytics |
| Faster R-CNN (ResNet50) | high | low (1–5 FPS CPU) | high | ~160 MB+ | Available (torchvision) |
| SSD MobileNet | lower | highest among heavy models | low | small | Available (torchvision) |
| EfficientDet | — | — | — | — | Unavailable |
| Grounding DINO | open-vocab | low | high | large | Optional |

**BEST ACCURACY (expected on COCO-like):** Faster R-CNN or larger YOLO / RT-DETR  
**BEST SPEED / LOW-RESOURCE:** YOLO11n or SSD MobileNet  
**BEST BALANCED:** YOLO11s or YOLO11n  

Exact numbers must be measured on the target hardware with a proper validation set. The application exposes live FPS / inference time so the operator can choose.

---

## 5. Architecture (Preserved + Extended)

- **Object Detection:** modular factory (`utils/models.py`) — YOLO11 family, RT-DETR, torchvision Faster R-CNN, SSD MobileNet; optional slots for EfficientDet / Grounding DINO.
- **Pose:** YOLO-Pose (MoveNet-style keypoints) + optional MediaPipe.
- **Tracking:** existing ByteTrack / Ultralytics tracker + anonymous Person #IDs; enhanced real movement metrics from coordinate history.
- **Movement:** real displacement / velocity / direction / sudden-movement labels (no random values).
- **Suspicion:** existing explainable heuristic (object risk, movement, body activity, ROI, confidence) — preserved.
- **Auth:** existing `AIVISION_PASSWORD` / manager password from `.env` — **unchanged** (value remains as provided).
- **Dashboard:** Flask + SocketIO; live camera + analytics panel; event timeline; alerts with cooldown.
- **START.bat:** preserved and kept functional.

---

## 6. Known Limitations

1. Full multi-model fine-tuning and large-scale mAP tables were not executed in this constrained environment.  
2. EfficientDet and full Grounding DINO are marked unavailable by default to avoid breaking the core app.  
3. Approximate m/s depends on a configurable px-per-meter calibration (default 80).  
4. No face recognition / identity — anonymous tracking only (by design).  
5. Alerts are **POTENTIAL SECURITY RISK** only; human verification required.  
6. Webcam / USB / video file supported; RTSP possible via OpenCV where the environment allows.

---

## 7. How to run

```bat
START.bat
```
or
```bash
python app.py
```
Login uses the existing password configured in `.env` (`AIVISION_PASSWORD`).

Select detection / pose model from the dashboard (or API) once the model selector UI is wired.

---

## 8. Authentication configuration location

- File: `.env`  
- Keys: `AIVISION_PASSWORD`, `AIVISION_MANAGER_PASSWORD`  
- **Do not change or expose the existing password.** Current value is preserved from the supplied project.

---

## 9. Separate builds

See the generated ZIP packages:

- `SafeVision_YOLO.zip` — core + YOLO11 focus  
- `SafeVision_RTDETR.zip` — RT-DETR oriented  
- `SafeVision_FasterRCNN.zip` — torchvision Faster R-CNN  
- `SafeVision_SSD_MobileNet.zip` — low-resource SSD  

Each contains source, requirements, START.bat, README, config, and this report.

---

**Honesty statement:** Metrics that could not be measured on real held-out security imagery in this environment are marked as approximate or “TRAINING NOT COMPLETED”. No 100% accuracy claims are made.
