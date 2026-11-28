# SafeVision Object Classifier

Secondary **image classification** stage for the AI Vision / SafeVision Monitor stack.

## Architecture recommendation

The existing app already uses:
- YOLO Pose + YOLO Detect (`yolo11n-pose.pt`, `yolo11n.pt`)
- Optional `weapon_model.pt` detection
- Heuristic harmful-class matching (`utils/harmful.py`)

**Do not replace detection with classification alone.**

Best fit for this project:
1. Keep YOLO detection / weapon model for localization.
2. Optionally classify **crops** (or full frame) with a lightweight YOLO-cls model.
3. Raise a **potential** safety alert only if:
   - predicted class is in the harmful set
   - confidence ≥ threshold (default 0.70)
   - stable across N frames (default 3)
4. Always require **human verification**.

Model choice: **yolo11n-cls** (Ultralytics) — same ecosystem, good CPU performance.

## Dataset layout

```
dataset/
  train/<class>/*.jpg
  val/<class>/*.jpg
  test/<class>/*.jpg
  classes.txt
  class_names.json
  dataset_info.txt
```

40 classes: 9 harmful + 30 everyday + `other_object`.

Current state: structure + synthetic **seed** images for 10 classes (pipeline testing only).
**Replace seeds with real public/legal photos before real training.**

## Commands

```bash
# 1) Validate dataset
python classification/check_classification_dataset.py

# 2) Train (after populating real images)
python classification/train_classifier.py --epochs 30 --imgsz 224 --batch 16

# 3) Evaluate on test split
python classification/evaluate_classifier.py

# 4) Predict one image
python classification/predict_classifier.py path/to/image.jpg

# 5) Start SafeVision Monitor (existing app)
python app.py
# or double-click START.bat on Windows
```

## Enable in the live app

1. Train and obtain `models/classifier_best.pt`
2. In `config.py` or environment:
   - `CLASSIFIER_MODEL_PATH = "models/classifier_best.pt"`
   - `CLASSIFIER_ENABLED = True`
3. Restart the app. Classifier runs as an optional secondary stage;
   existing pose/detection/alerts remain unchanged.

## Safety

Classifier output is **never** treated as proof of an incident.
Harmful labels only produce “Potential Safety Alert — HUMAN VERIFICATION REQUIRED”.
