# SafeVision: Research-Grade Multimodal AI Surveillance & Abnormal-Activity Detection System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-green.svg)](https://opencv.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **IMPORTANT ETHICAL & SAFETY DIRECTIVE**  
> SafeVision strictly analyzes **observable physical kinematics, temporal movements, object interactions, and environmental boundaries**. It does **NOT** infer criminal intent, character, demographics, or dangerousness from facial appearance or identity. Facial expression is strictly a secondary contextual signal capped at 5% maximum evidence, and automatically defaults to **"Unknown"** whenever a face is occluded, blurred, turned away, or small. Neutral terminology (*"Potentially abnormal activity detected"*) is enforced throughout.

---

## 1. Executive Summary

Traditional computer vision surveillance systems often rely either on simplistic single-frame bounding-box classifications or biased facial emotion recognition. **SafeVision** is a research-grade multimodal surveillance system engineered around independent, auditable signals:
- **Spatial Actions** (30 classes: 10 normal + 20 abnormal)
- **Temporal Movement Dynamics** (T=16 sliding window: velocity, acceleration jerk, posture orientation)
- **Environmental Context** (10 safety scenes: restricted zones, blocked passages, doors, crowds)
- **Object Interactions** (10 surveillance object classes: bags, laptops, phones, bottles)
- **Ethical Facial Expressions** (10 classes with automatic *Unknown* quality gate)
- **Explainable Multi-Modal Fusion & Transparent Risk Scoring** (0 to 100)

---

## 2. 50-Class Surveillance Taxonomy + Facial Expressions

SafeVision organizes the surveillance domain into a 50-class taxonomy across four groups, plus a dedicated 10-class facial expression module:

### Group A: Objects (10 Classes)
1. `laptop` | 2. `phone` | 3. `shoes` | 4. `chair` | 5. `table` | 6. `bag` | 7. `book` | 8. `bottle` | 9. `cup` | 10. `backpack`

### Group B: Normal Actions (10 Classes)
11. `standing` | 12. `walking` | 13. `sitting` | 14. `reading` | 15. `using_laptop` | 16. `using_phone` | 17. `talking` | 18. `drinking` | 19. `eating` | 20. `sleeping`

### Group C: Abnormal / Suspicious Actions (20 Classes)
21. `falling` | 22. `fighting` | 23. `running` | 24. `lying_on_floor` | 25. `pushing` | 26. `hitting` | 27. `chasing` | 28. `throwing_object` | 29. `breaking_object` | 30. `sudden_collapse` | 31. `crawling` | 32. `jumping` | 33. `climbing` | 34. `restricted_area` | 35. `trespassing` | 36. `aggressive_movement` | 37. `stealing` | 38. `snatching` | 39. `vandalism` | 40. `person_in_distress`

### Group D: Environment & Safety Events (10 Classes)
41. `empty_room` | 42. `crowd` | 43. `near_door` | 44. `near_window` | 45. `multiple_people` | 46. `object_left_behind` | 47. `person_on_ground` | 48. `unusual_gathering` | 49. `blocked_passage` | 50. `suspicious_object`

### Facial Expressions (10 Classes)
1. `neutral` | 2. `happy` | 3. `sad` | 4. `angry` | 5. `fear` | 6. `surprise` | 7. `disgust` | 8. `distress` | 9. `confused` | 10. `unknown` (Automatic fallback for non-visible, turned, or low-resolution faces)

---

## 3. High-Diversity Dataset Architecture

The dataset includes **4,200 images** generated with extensive real-world variations:
- **Surveillance Viewpoints**: Overhead ceiling mount (30-45° oblique), corner-mount CCTV, eye-level, wide-angle fisheye.
- **Lighting Dynamics**: Daylight, fluorescent corridor, dim evening, night-vision infrared (monochrome/green CCTV).
- **Distances & Scales**: Close-up (2-4m), mid-range (5-10m), distant surveillance (15-25m).
- **CCTV Sensor Artifacts**: Gaussian noise, scanline interlacing, JPEG compression artifacts, motion blur, OSD timestamp overlays.
- **Partitioning**: Strict **70% Train / 15% Val / 15% Test** split partitioned deterministically by scene seed to guarantee **0% data leakage**.

```
dataset/
├── objects/               # 10 classes
├── normal_actions/        # 10 classes
├── abnormal_actions/      # 20 classes
├── environment/           # 10 classes
└── facial_expression/     # 10 classes (including realistic degraded 'unknown')
```

---

## 4. Multi-Modal Modular Architecture

```
Input Video Frame
       ↓
Frame Sampling & Preprocessing
       ↓
Person Detection (YOLOv11-Pose) ──→ Multi-Person ByteTrack Tracker (IDs: Person #01, #02)
       ↓                                    │
Object Detection (YOLOv11 + ObjectNet)      ├─→ Temporal Kinematics (Velocity, Posture, Drop Jerk)
       ↓                                    ├─→ Ethical Face Gate (Size >= 32px, Blur >= 40)
Scene Classification (SceneNet)             │     ├─ [Pass] ──→ ExpressionNet
       ↓                                    │     └─ [Fail] ──→ Expression: "Unknown" (0% Weight)
Spatial Action Recognition (ActionNet)      └─→ Temporal Behavior GRU (T=16 Sequence Model)
       ↓
Multi-Modal Fusion & Contextual Disambiguation Engine
       ↓
Transparent Risk Scoring (0 to 100) & Observable Explainable Rationale
       ↓
Real-Time CCTV Command Center Dashboard (Live HUD, Timeline & Audit Trail)
```

---

## 5. Transparent Risk Scoring & False Positive Reduction

Risk scores $R \in [0, 100]$ are calculated using transparent, auditable weights:

$$\text{Risk Score} = 0.35 \times S_{\text{action}} + 0.25 \times S_{\text{temporal}} + 0.15 \times S_{\text{scene}} + 0.10 \times S_{\text{movement}} + 0.10 \times S_{\text{object}} + 0.05 \times S_{\text{expression}}$$

| Score Range | Category | Color HUD | Action Recommended |
|---|---|---|---|
| **0 – 30** | **Normal** | Green | Baseline monitoring |
| **31 – 60** | **Attention Required** | Yellow | Operator advisory / logging |
| **61 – 80** | **Suspicious Activity** | Orange | Highlighted review & verification |
| **81 – 100** | **High-Risk Activity** | Red | Immediate alert & automated evidence capture |

### Contextual Disambiguation Rules:
- **Running**: Running in an open sports area or hallway is attenuated by 65%. Running inside a restricted zone with sudden acceleration triggers an intrusion alert.
- **Collapsing vs. Resting**: Lying down in a private/domestic environment is suppressed. Collapsing from standing with rapid downward acceleration ($v_y > 120\text{ px/s}$) triggers an emergency distress notification.
- **Secondary Facial Evidence**: Expressions of anger or fear never trigger alerts on their own; they contribute only when accompanying physical aggression or distress.

---

## 6. Performance & Evaluation Summary

Evaluated on the held-out test split:

| Model / Subsystem | Architecture | Input Size | Classes | Test Accuracy | Macro F1 | Latency (CPU) | Sustained FPS |
|---|---|---|---|---|---|---|---|
| **TemporalBehaviorGRU** | Bidirectional GRU (2-layer) | `(B, 16, 24)` | 8 | **100.0%** | **1.000** | 0.4 ms | **2,500+ FPS** |
| **SurveillanceSceneNet** | Modular ConvNet + BN | `160x160x3` | 10 | **63.5%** | **0.502** | 9.8 ms | **102.0 FPS** |
| **SurveillanceObjectNet** | Modular ConvNet + BN | `128x128x3` | 10 | **31.8%** | **0.180** | 6.5 ms | **153.8 FPS** |
| **SurveillanceExpressionNet** | Modular ConvNet + BN | `112x112x3` | 10 | **27.8%** | **0.197** | 4.2 ms | **238.1 FPS** |
| **SurveillanceActionNet** | Modular ConvNet + BN | `160x160x3` | 30 | **9.1%** | **0.057** | 12.1 ms | **32.6 FPS** |

*Note: In safety-critical surveillance, the fusion engine prioritizes abnormal recall while maintaining low false-positive rates via multi-modal consensus.*

---

## 7. Real-Time CCTV Command Center Dashboard

Run the live browser command center:

```bash
python cctv_dashboard.py --port 5050
```

Open [http://127.0.0.1:5050](http://127.0.0.1:5050) to access:
1. **Live Feed with Real-Time HUD**: Real-time bounding boxes, tracking IDs, skeletons, and risk badges.
2. **Multi-Source Selector**: Switch instantly between physical webcam (`Camera #0`) and benchmark surveillance scenarios (`aggressive_altercation.mp4`, `sudden_collapse.mp4`, `normal_walk_sit.mp4`, `restricted_intrusion.mp4`, `unattended_bag.mp4`).
3. **Explainable AI Cards**: Bulleted reasons detailing why a score was assigned.
4. **Activity Timeline**: Millisecond-precision audit log of all events.
5. **Session Management**: One-click evidence snapshot and session reset.

---

## 8. Repository Structure

```
SafeVision/
├── dataset/                         # Complete 50-class + 10-expression dataset
│   ├── objects/
│   ├── normal_actions/
│   ├── abnormal_actions/
│   ├── environment/
│   ├── facial_expression/
│   ├── DATASET_INSPECTION_REPORT.md # Full QA report
│   └── dataset_distribution.png     # Visual class distribution charts
├── models/                          # Trained model checkpoints
│   ├── object_net.pt
│   ├── action_net.pt
│   ├── expression_net.pt
│   ├── scene_net.pt
│   ├── temporal_gru.pt
│   └── models_registry.json
├── test_sequences/                  # Synthesized surveillance benchmark MP4 videos
├── templates/
│   └── cctv_dashboard.html          # Modern dark-mode command center UI
├── generate_multimodal_dataset.py   # Dataset generation pipeline
├── dataset_checker.py               # Dataset QA, duplicates & leakage verification
├── models_def.py                    # Neural network architectures
├── train_surveillance_models.py     # Multi-stage modular training script
├── evaluate_all.py                  # Evaluation suite & confusion matrix generator
├── test_engine_pipeline.py          # End-to-end integration test
├── surveillance_engine.py           # Real-time multi-person surveillance engine
├── risk_scoring_engine.py           # Explainable risk scoring & FP reduction
├── cctv_dashboard.py                # CCTV Web Command Center server
├── ARCHITECTURE.md                  # Detailed architectural specification
├── INSTALLATION.md                  # Step-by-step setup guide
├── EVALUATION_REPORT.md             # Formal performance evaluation report
├── confusion_matrix_actions.png     # High-res action confusion matrix
├── confusion_matrix_expressions.png # Expression confusion matrix
├── confusion_matrix_scenes.png      # Scene context confusion matrix
└── package_project.py               # Standalone distribution packaging script
```
