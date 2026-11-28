# SafeVision Installation & Quickstart Guide

This guide describes how to install, configure, train, and run the SafeVision research-grade multimodal surveillance and abnormal activity detection system on Windows, Linux, or macOS.

---

## 1. System Requirements

- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS
- **Python**: Version 3.10 to 3.14
- **Hardware**:
  - **CPU**: Modern quad-core or higher (supports 25-35 FPS inference with lightweight ConvNets)
  - **GPU (Optional)**: NVIDIA GPU with CUDA 11.8+ / 12.0+ for accelerated training and high-throughput multi-stream inference
  - **RAM**: Minimum 8 GB (16 GB recommended)
  - **Disk Space**: ~1.5 GB for project, dataset, and model checkpoints

---

## 2. Environment Setup

### A. Clone or Extract Project
```bash
cd SafeVision
```

### B. Create Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### C. Install Dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu  # or cu121 for GPU
pip install ultralytics opencv-python flask flask-socketio matplotlib pandas numpy
```

---

## 3. Dataset Generation & Quality Verification

To generate the complete 50-class + 10-expression multimodal surveillance dataset with zero-leakage 70/15/15 train/val/test splits:

```bash
# Generate 70 diverse surveillance samples per class across all 60 categories
python generate_multimodal_dataset.py --output dataset --samples 70

# Run automated dataset quality assurance & generate distribution charts
python dataset_checker.py --dataset dataset
```

Reports generated:
- `dataset/DATASET_INSPECTION_REPORT.md`
- `dataset/dataset_inspection_report.json`
- `dataset/dataset_distribution.png`

---

## 4. Model Training

Train the specialized modular models across Stage 1 to Stage 5:

```bash
# Multi-stage modular training pipeline
python train_surveillance_models.py --dataset dataset --models models --epochs 5 --batch-size 32
```

Trained checkpoints saved in `models/`:
- `object_net.pt` (Object classifier for 10 surveillance items)
- `action_net.pt` (Action recognition net for 30 action classes)
- `expression_net.pt` (Facial expression classifier with Unknown gate)
- `scene_net.pt` (Environmental context classifier for 10 scene classes)
- `temporal_gru.pt` (Temporal behavior sequence model)
- `models_registry.json` (Taxonomy mapping & model paths)

---

## 5. Model Evaluation Suite

Run comprehensive evaluations on the held-out test split:

```bash
python evaluate_all.py --dataset dataset --models models --output .
```

Outputs generated:
- `EVALUATION_REPORT.md` (Formal evaluation report with Accuracy, Precision, Recall, F1, FPR, FNR, Latency, FPS)
- `eval_metrics.json` (Full per-class metrics dictionary)
- `confusion_matrix_actions.png`
- `confusion_matrix_expressions.png`
- `confusion_matrix_scenes.png`

---

## 6. Running the Real-Time CCTV Command Center Dashboard

Launch the interactive CCTV dashboard:

```bash
python cctv_dashboard.py --port 5050
```

Then open your browser to:
[http://127.0.0.1:5050](http://127.0.0.1:5050)

### Dashboard Features:
1. **Live Camera & Scenario Switcher**: Toggle seamlessly between your physical webcam (`Camera #0`) and 5 benchmark test video clips (`Normal Walk & Sit`, `Sudden Collapse`, `Restricted Intrusion`, `Unattended Bag`, `Aggressive Altercation`).
2. **Multi-Person Tracking HUD**: Live bounding boxes with tracking IDs, actions, expressions, and color-coded risk bars.
3. **Transparent Explainability Card**: Real-time bulleted breakdown of the exact observable physical signals that contributed to the score.
4. **Activity Timeline**: Timestamped audit trail of all safety alerts.
5. **Snapshot & Session Reset**: One-click evidence capture and counter clearing.

---

## 7. Command Line Testing

To run the pipeline verification on all benchmark test video clips headless:

```bash
# Generate scenario videos
python create_test_sequences.py --output test_sequences

# Run automated end-to-end pipeline test
python test_engine_pipeline.py
```
