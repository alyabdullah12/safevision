# SafeVision AI Command Center — Evidence-Based Project Cleanup Report

- **Project Root**: `E:\New folder (6)\SafeVision`
- **Audit Date**: `2026-10-13`
- **Quarantine Directory**: `E:\New folder (6)\SafeVision\cleanup_quarantine\` (Permanently deleted after verification & user confirmation)
- **Machine-Readable Manifest**: [`results/cleanup/cleanup_manifest.json`](file:///E:/New%20folder%20(6)/SafeVision/results/cleanup/cleanup_manifest.json)
- **Permanent Deletions Performed**: **`79` confirmed Category A files (`2,674,293 bytes` / `2.55 MB`)** permanently removed after quarantine verification.

---

## 1. Total Files and Directories Inspected

| Scope | Files | Directories | Total Size |
| :--- | :---: | :---: | :---: |
| **Complete Workspace (`E:\New folder (6)\SafeVision`)** | `101,340` | `6,011` | `2,510.09 MB` (`2.45 GB`) |
| `venv/` (Active Python `3.14.2` Runtime Environment) | `35,519` | `2,953` | `1,069.51 MB` |
| `venv_fer/` (Secondary Python `3.12.10` Training Environment) | `29,892` | `2,970` | `1,032.67 MB` |
| `dataset/` (`train`: `28,675`, `val`: `3,608`, `test`: `3,604` + manifest) | `35,815` | `25` | `63.61 MB` |
| `models/` (Official Checkpoints & Historical Training Runs) | `30` | `5` | `159.14 MB` |
| `results/`, `backups/`, `logs/`, `evidence/`, `recordings/`, `static/`, `templates/`, `inference/`, `utils/`, `training/`, Root Source Files | `84` | `58` | `185.16 MB` |

- **Git Status**: Git is not installed or initialized in this repository (`git_available: False`). Full file-level SHA-256 verification and directory-preserving quarantine (`cleanup_quarantine/`) were used as the safety mechanism alongside existing backups (`backups/phase2_backup/`, `backups/phase3_backup/`, and `models/best_model_original_backup.pt`).

---

## 2. Files Classified as Unused (Candidate Table)

Every cleanup candidate was audited across static Python AST imports, dynamic `importlib`/`__file__`/`os.path` constructions, Flask routes (`url_for`, `send_from_directory`), HTML templates (`src`, `href`), JavaScript (`fetch`, DOM image paths), CSS assets, batch scripts (`START.bat`), validation suites (`validate.py`), and project documentation (`README.md`, `INSTALLATION.md`, `ARCHITECTURE.md`, `EVALUATION_REPORT.md`, `presentation.html`).

### Classification Key
- **Category A**: Confirmed unused / duplicate / obsolete / regenerable — **Safe to quarantine immediately**
- **Category B**: Probably unused by active runtime, but requires manual user confirmation before removal
- **Category C**: Required by the live Flask application (`app.py`)
- **Category D**: Required for testing, training, evaluation, installation, or FYP presentation/demo
- **Category E**: Protected backup or historical artifact — **Preserve**
- **Category F**: Generated runtime/cache file that can be regenerated safely

### Complete Candidate Audit Table

| File / Directory Path | Type | Why It Appears Unused / Redundant | Static & Dynamic Reference Evidence | Runtime Needed? | Risk if Removed | Category | Action Taken |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `accuracy.png` (`154,513 B`) | Duplicate PNG | Root-level copy of `results/accuracy.png` with identical SHA-256 (`fc11cd1c861a2adb`). | `templates/index.html` and `presentation.html` exclusively reference `/results/accuracy.png`. | No | None | **A** | **Quarantined** |
| `confusion_matrix.png` (`198,638 B`) | Duplicate PNG | Root-level copy of `results/confusion_matrix.png` with identical SHA-256 (`cdb4f93ef4555265`). | `templates/index.html` and `presentation.html` exclusively reference `/results/confusion_matrix.png`. | No | None | **A** | **Quarantined** |
| `training_loss.png` (`145,597 B`) | Duplicate PNG | Root-level copy of `results/training_loss.png` with identical SHA-256 (`9c3e6b042dba6a57`). | `templates/index.html` and `presentation.html` exclusively reference `/results/training_loss.png`. | No | None | **A** | **Quarantined** |
| `validation_loss.png` (`101,314 B`) | Duplicate PNG | Root-level copy of `results/validation_loss.png` with identical SHA-256 (`5b8a6d5b3c3b0310`). | `presentation.html` exclusively references `results/validation_loss.png`. | No | None | **A** | **Quarantined** |
| `classification_report.txt` (`642 B`) | Obsolete Text Report | Outdated root report (`642 B`) superseded by canonical `results/classification_report.txt` (`1,030 B`). | `0` references across all code, routes, templates, tests, and docs. | No | None | **A** | **Quarantined** |
| `check_env.py` (`947 B`) | Temp Debug Script | 29-line one-off package print script from initial setup. | `0` references anywhere; superseded by `validate.py`. | No | None | **A** | **Quarantined** |
| `selftest.py` (`2,293 B`) | Obsolete Test Script | Early 67-line import check script superseded by `validate.py`. | `0` references in code, batch scripts, or docs. | No | None | **A** | **Quarantined** |
| `review.py` (`2,093 B`) | Temp Debug Script | One-off 54-line script printing `dataset_manifest.json` keys. | `0` references anywhere. | No | None | **A** | **Quarantined** |
| `frontend_qa.py` (`11,174 B`) | Temp Debug Script | Ad-hoc QA script that mutates live `config.json` on disk. | `0` references anywhere; superseded by `validate.py` and `results/phase3/test_realworld_scenarios.py`. | No | None | **A** | **Quarantined** |
| `qa_probe.py` (`17,450 B`) | Temp Debug Script | Ad-hoc endpoint probe script superseded by `validate.py`. | `0` references anywhere. | No | None | **A** | **Quarantined** |
| `smoke_test.py` (`9,490 B`) | Destructive Legacy Script | Legacy test script that calls `os.remove('logs/events.csv')` during execution, deleting live event history. | `0` references anywhere; superseded by `validate.py`. | No | None (safer removed) | **A** | **Quarantined** |
| `inspect_dataset.py` (`3,584 B`) | Obsolete Script | Early root dataset counter superseded by `training/verify_dataset.py` and `dataset_checker.py`. | `0` references in code, docs, or `presentation.html`. | No | None | **A** | **Quarantined** |
| `inference/test_reload.py` (`2,157 B`) | Temp Debug Script | 46-line one-off test for `EmotionModel.reload()`. | `0` references in `inference/__init__.py`, `app.py`, or `validate.py`. | No | None | **A** | **Quarantined** |
| `training/quick_test.py` (`5,267 B`) | Obsolete Training Script | Legacy 3-epoch test script that previously overwrote production `results/` before `app.py` isolated `/api/training/quick_test`. | `0` references in `app.py`, `validate.py`, or docs. | No | None | **A** | **Quarantined** |
| `static/img/detected_threat.jpg` (`4,193 B`) | Unreferenced Static Image | Unused placeholder image in `static/img/`. | `0` references across HTML, JS, CSS, Python, or docs (`detected_face.jpg` IS used in `static/js/app.js:2635` and was kept). | No | None | **A** | **Quarantined** |
| `static/img/preview_face_ref.jpg` (`2,073 B`) | Unreferenced Static Image | Unused reference thumbnail in `static/img/`. | `0` references across HTML, JS, CSS, Python, or docs. | No | None | **A** | **Quarantined** |
| `static/img/preview_threat_ref.jpg` (`1,630 B`) | Unreferenced Static Image | Unused reference thumbnail in `static/img/`. | `0` references across HTML, JS, CSS, Python, or docs. | No | None | **A** | **Quarantined** |
| `config/config.json` (`595 B`) | Obsolete Duplicate Config | Stale 5-key JSON file (`camera_index`, `confidence_threshold`, etc.) inside `config/` subfolder. | `config.py:18` loads root `config.json` (`BASE_DIR / 'config.json'`), never `config/config.json`. | No | None | **A** | **Quarantined** |
| `requirements-efficientdet.txt` (`321 B`) | Abandoned Dependency File | Optional EfficientDet dependency list from an abandoned model experiment. | `0` references in `START.bat`, `INSTALLATION.md`, `README.md`, or code. | No | None | **A** | **Quarantined** |
| `CHANGES_2026-09-05.md` (`9,607 B`) | Obsolete Changelog | Historical changelog referencing removed legacy files (`legacy_fer_cnn.py`). | `0` references in active docs or `presentation.html`. | No | None | **A** | **Quarantined** |
| `runs/classify/val/*` (`8` files, `863,183 B`) | Temp Ultralytics Output | Default Ultralytics auto-generated `runs/classify/val/` directory from an old CLI validation run. | `0` references in `app.py`, `templates/`, `presentation.html`, or docs (canonical results are in `results/`). | No | None | **A** | **Quarantined** |
| `evidence/alert_2026-10-12_*_ID-99.jpg` (`10` files, `235,280 B`) | Synthetic Test Artifacts | 10 identical synthetic black-frame images (`23,528 B` each, SHA-256 `29c5140055f79139`) written by repeated runs of `validate.py` Section `[10]`. | Real camera evidence (`alert_2026-09-18_06-46-*_ID-01.jpg`) is preserved; synthetic `ID-99` test dumps are clutter. | No | None | **A** | **Quarantined** |
| `__pycache__/*` & `.pytest_cache/*` (`41` files, `902,259 B`) | Regenerable Cache (`F`/`A`) | Compiled `.pyc` bytecode (including stale `.cpython-312.pyc` files) and pytest cache state. | Automatically regenerated by Python when modules are imported. | No | None | **A / F** | **Quarantined** |
| `venv_fer/` (`29,892` files, `1,032.67 MB`) | Secondary Virtualenv | Older Python `3.12.10` virtual environment created during initial FER training; `START.bat` and `validate.py` exclusively use `venv/` (Python `3.14.2`). | `0` code/script references, **but** `venv_fer` contains `scikit-learn` and `matplotlib` (which are not installed in `venv`). | No (for live app) | Needed only if re-running `training/evaluate_model.py` without installing `scikit-learn`/`matplotlib` into `venv/`. | **B** | **Preserved (Flagged for Manual Review)** |
| `yolo11s.pt`, `yolov8n.pt`, `yolov8s.pt` (`3` files, `48.45 MB`) | Alternative Root Checkpoints | Root-level YOLO weights not loaded by default in `config.py`. | `yolo11s.pt` is referenced in `utils/models.py:344` (`AVAILABLE_YOLO_MODELS`), and all 3 are listed in `presentation.html:1000`. | Optional | Would break model-HotSwap to `yolo11s.pt` or contradict `presentation.html` repository tree. | **B / D** | **Preserved** |
| `models/cls_runs/fer_yolov8n_cls/` (`21` files, `8.37 MB`) | Historical Training Run | Original Ultralytics training run folder (`best.pt`, `last.pt`, `results.csv`, batch plots). | Referenced in `training/train_model.py` (`project="models/cls_runs"`, `name="fer_yolov8n_cls"`). | No | Historical provenance of `models/best_model.pt`. | **E** | **Preserved** |

---

## 3. Files Moved to Quarantine (`cleanup_quarantine/`)

A total of **79 files (`2,674,293 bytes` / `2.55 MB`)** were safely moved into `E:\New folder (6)\SafeVision\cleanup_quarantine\` with their exact relative paths preserved:

1. **Duplicate Root-Level Plot & Report Files (`5 files`, `600,704 bytes`)**:
   - `cleanup_quarantine/accuracy.png` (`154,513 B`)
   - `cleanup_quarantine/confusion_matrix.png` (`198,638 B`)
   - `cleanup_quarantine/training_loss.png` (`145,597 B`)
   - `cleanup_quarantine/validation_loss.png` (`101,314 B`)
   - `cleanup_quarantine/classification_report.txt` (`642 B`)
2. **Unused, Obsolete, or Destructive Temporary Python Scripts (`9 files`, `54,448 bytes`)**:
   - `cleanup_quarantine/check_env.py` (`947 B`)
   - `cleanup_quarantine/selftest.py` (`2,293 B`)
   - `cleanup_quarantine/review.py` (`2,093 B`)
   - `cleanup_quarantine/frontend_qa.py` (`11,174 B`)
   - `cleanup_quarantine/qa_probe.py` (`17,450 B`)
   - `cleanup_quarantine/smoke_test.py` (`9,490 B`)
   - `cleanup_quarantine/inspect_dataset.py` (`3,584 B`)
   - `cleanup_quarantine/inference/test_reload.py` (`2,157 B`)
   - `cleanup_quarantine/training/quick_test.py` (`5,267 B`)
3. **Unreferenced Static Preview Images (`3 files`, `7,896 bytes`)**:
   - `cleanup_quarantine/static/img/detected_threat.jpg` (`4,193 B`)
   - `cleanup_quarantine/static/img/preview_face_ref.jpg` (`2,073 B`)
   - `cleanup_quarantine/static/img/preview_threat_ref.jpg` (`1,630 B`)
4. **Redundant Configuration, Dependency & Changelog Files (`3 files`, `10,523 bytes`)**:
   - `cleanup_quarantine/config/config.json` (`595 B`)
   - `cleanup_quarantine/requirements-efficientdet.txt` (`321 B`)
   - `cleanup_quarantine/CHANGES_2026-09-05.md` (`9,607 B`)
5. **Unreferenced Ultralytics Validation Run Outputs (`8 files`, `863,183 bytes`)**:
   - `cleanup_quarantine/runs/classify/val/confusion_matrix.png` (`134,548 B`)
   - `cleanup_quarantine/runs/classify/val/confusion_matrix_normalized.png` (`152,038 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch0_labels.jpg` (`88,632 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch0_pred.jpg` (`91,341 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch1_labels.jpg` (`95,708 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch1_pred.jpg` (`99,227 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch2_labels.jpg` (`99,496 B`)
   - `cleanup_quarantine/runs/classify/val/val_batch2_pred.jpg` (`102,193 B`)
6. **Synthetic `ID-99` Validation Test Screenshots (`10 files`, `235,280 bytes`)**:
   - `cleanup_quarantine/evidence/alert_2026-10-12_21-25-28_ID-99.jpg` through `alert_2026-10-12_23-41-55_ID-99.jpg` (`10 × 23,528 B`)
7. **Bytecode & Pytest Cache Files (`41 files`, `902,259 bytes`)**:
   - `cleanup_quarantine/.pytest_cache/*` (`5 files`)
   - `cleanup_quarantine/__pycache__/*.pyc`, `inference/__pycache__/*.pyc`, `training/__pycache__/*.pyc`, `utils/__pycache__/*.pyc` (`36 files`, including stale `.cpython-312.pyc` artifacts)

In addition, empty directories left behind by quarantined files (`config/`, `runs/classify/val/`, `runs/classify/`, `runs/`, `.pytest_cache/`) were cleanly removed.

---

## 4. Files Intentionally Preserved (`Categories B, C, D, E`)

1. **Core Production Application (`Category C`)**:
   - [`app.py`](file:///E:/New%20folder%20(6)/SafeVision/app.py), [`config.py`](file:///E:/New%20folder%20(6)/SafeVision/config.py), [`config.json`](file:///E:/New%20folder%20(6)/SafeVision/config.json), [`START.bat`](file:///E:/New%20folder%20(6)/SafeVision/START.bat), [`requirements.txt`](file:///E:/New%20folder%20(6)/SafeVision/requirements.txt)
   - [`inference/`](file:///E:/New%20folder%20(6)/SafeVision/inference/__init__.py) (`__init__.py`, `emotion_detector.py`, `face_detector.py`, `preprocess.py`, `realtime_webcam.py`)
   - [`utils/`](file:///E:/New%20folder%20(6)/SafeVision/utils/__init__.py) (`__init__.py`, `camera.py`, `dataset_Inspector.py`, `Drawing.py`, `logger.py`, `models.py`, `schemas.py`, `tracker.py`)
   - [`templates/`](file:///E:/New%20folder%20(6)/SafeVision/templates/index.html) (`index.html`, `login.html`, `cctv_dashboard.html`)
   - [`static/`](file:///E:/New%20folder%20(6)/SafeVision/static/js/app.js) (`css/styles.css`, `js/app.js`, `img/detected_face.jpg`)
2. **Active & Standalone Model Checkpoints (`Category C & D`)**:
   - `models/best_model.pt` (`3.02 MB`), `models/yolo26n.pt` (`5.30 MB`), `models/yolo26n-pose.pt` (`6.06 MB`), `models/face_detection_yunet_2023mar.onnx` (`227.6 KB`)
   - `models/action_net.pt`, `models/scene_net.pt`, `models/expression_net.pt`, `models/object_net.pt`, `models/temporal_gru.pt`
   - Root `yolo11s.pt`, `yolov8n.pt`, `yolov8s.pt`
3. **Training, Evaluation, Validation & Presentation Assets (`Category D`)**:
   - [`validate.py`](file:///E:/New%20folder%20(6)/SafeVision/validate.py), [`presentation.html`](file:///E:/New%20folder%20(6)/SafeVision/presentation.html), [`README.md`](file:///E:/New%20folder%20(6)/SafeVision/README.md), [`ARCHITECTURE.md`](file:///E:/New%20folder%20(6)/SafeVision/ARCHITECTURE.md), [`INSTALLATION.md`](file:///E:/New%20folder%20(6)/SafeVision/INSTALLATION.md), [`EVALUATION_REPORT.md`](file:///E:/New%20folder%20(6)/SafeVision/EVALUATION_REPORT.md), [`AUDIT_REPORT.md`](file:///E:/New%20folder%20(6)/SafeVision/AUDIT_REPORT.md)
   - `training/` (`train_model.py`, `evaluate_model.py`, `verify_dataset.py`, `__init__.py`)
   - `results/` (`evaluation_metrics.json`, `classification_report.txt`, `dataset_report.txt`, `training_history.json`, `accuracy.png`, `confusion_matrix.png`, `training_loss.png`, `validation_loss.png`, `quick_test/`, `phase3/`, `cleanup/`)
   - Standalone Multimodal Prototype Suite (`cctv_dashboard.py`, `surveillance_engine.py`, `risk_scoring_engine.py`, `models_def.py`, `train_surveillance_models.py`, `evaluate_all.py`, `generate_multimodal_dataset.py`, `dataset_checker.py`, `create_test_sequences.py`, `test_engine_pipeline.py`, `test_sequences/*.mp4`)
   - Real camera evidence (`evidence/alert_2026-09-18_06-46-*_ID-01.jpg`) and recordings (`recordings/*.mp4`)
4. **Protected Backups (`Category E`)**:
   - `backups/phase2_backup/`, `backups/phase3_backup/`, `models/best_model_original_backup.pt`, `models/cls_runs/fer_yolov8n_cls/`

---

## 5. Approximate Disk Space Recoverable

| Tier | Description | Files Count | Disk Space |
| :--- | :--- | :---: | :---: |
| **Tier 1 — Quarantined Now (`Category A`)** | Duplicate root plots, obsolete/debug scripts, unreferenced static images, redundant configs, stale `runs/`, synthetic `ID-99` test dumps, and cache files moved to `cleanup_quarantine/`. | `79` | **`2.55 MB`** (`2,674,293 B`) |
| **Tier 2 — Optional Manual Cleanup (`Category B`)** | Secondary `venv_fer/` (`1,032.67 MB`), unused root YOLO weights `yolov8n.pt` + `yolov8s.pt` (`29.14 MB`), and historical Ultralytics run folder `models/cls_runs/` (`8.37 MB`). | `29,915` | **`1,070.18 MB`** (`1.05 GB`) |
| **Total Potential Disk Recovery** | Tier 1 + Tier 2 combined | `29,994` | **`1,072.73 MB`** (`1.05 GB`) |

---

## 6. Dependency-Analysis Findings

1. **Dynamic Asset Serving in Flask (`app.py`)**:
   - `/results/<path:filename>` serves images/JSON from `results/`. All frontend (`templates/index.html`) and presentation (`presentation.html`) links use `results/*.png`, proving that the 4 root-level `.png` files (`accuracy.png`, `confusion_matrix.png`, `training_loss.png`, `validation_loss.png`) were unreferenced duplicates.
   - `static/js/app.js:2635` dynamically constructs `src="/static/img/detected_face.jpg"` as a fallback thumbnail when rendering threat log entries. A naive search of HTML templates alone would have missed this reference; our JS scan caught it and preserved `static/img/detected_face.jpg` while quarantining the 3 genuinely unreferenced images (`detected_threat.jpg`, `preview_face_ref.jpg`, `preview_threat_ref.jpg`).
2. **Configuration Loading (`config.py`)**:
   - `config.py:18` resolves `CONFIG_PATH = os.path.join(BASE_DIR, "config.json")`. The subfolder file `config/config.json` (`595 B`) was an orphaned artifact from an early directory layout and was never read by `config.py`.
3. **Destructive Legacy Test Scripts (`smoke_test.py` and `frontend_qa.py`)**:
   - Static inspection revealed that `smoke_test.py` executed `os.remove('logs/events.csv')` and `frontend_qa.py` mutated `config.json` during execution. Quarantining both scripts eliminates the risk of accidental data loss or configuration corruption.
4. **Dual Architecture Coexistence**:
   - The repository contains both the primary **Flask + YOLOv26 + YuNet + YOLOv8n-cls Command Center** (`app.py`) and the **Standalone Multimodal Surveillance Prototype** (`cctv_dashboard.py`, `surveillance_engine.py`, `risk_scoring_engine.py`, `models_def.py`). Because the standalone suite is thoroughly documented in `README.md`, `INSTALLATION.md`, `ARCHITECTURE.md`, `EVALUATION_REPORT.md`, and `presentation.html`, all of its files and checkpoints were preserved under **Category D**.

---

## 7. Tests Executed and Exact Results

### 7.1 Official Validation Suite (`.\venv\Scripts\python.exe validate.py`)
Executed after moving all 79 Category A files to `cleanup_quarantine/`:
- **Command**: `.\venv\Scripts\python.exe validate.py`
- **Result**: **`49 Passed, 0 Failed, 0 Warned`** (`Exit Code: 0`)
- **Sections Verified**:
  - `[1] Environment & Dependencies`: PASS (`Python 3.14.2`, PyTorch `2.11.0+cpu`, OpenCV `4.13.0`, Ultralytics `8.4.37`, Flask `3.1.3`)
  - `[2] Model Checkpoints & Real Inference`: PASS (`yolo26n.pt`, `yolo26n-pose.pt`, `best_model.pt`, `face_detection_yunet_2023mar.onnx`)
  - `[3] Dataset Integrity`: PASS (`35,887` total images: `28,675` train, `3,608` val, `3,604` test)
  - `[4] Evaluation Artifacts`: PASS (`71.23%` top-1 accuracy, `71.09%` macro F1)
  - `[5] Configuration`: PASS (`harmful_cooldown_sec == 6.0s`)
  - `[6] Flask API Routes`: PASS (`/api/health`, `/api/state`, `/api/model/status`, `/api/analytics`, `/api/events`, `/api/evidence`, `/api/recordings`, `/api/training/status`, `/api/detect/image`)
  - `[7] Emotion Detector Unit Test`: PASS
  - `[8] Tracker & Pose Unit Test`: PASS
  - `[9] Live Camera Availability Check`: PASS (`WEBCAM PHYSICAL TEST: AVAILABLE — 640x480 frame read succeeded`)
  - `[10] Phase 2 Discrepancy Regression Tests (ISS-01 .. ISS-07)`: PASS (all 13 checks passed; synthetic `ID-99` test artifact cleaned up after run)
  - `[11] Phase 3 Real-World Reliability Regression Tests (P3-01 .. P3-06)`: PASS

### 7.2 Post-Cleanup Functional & Reference Verification (`results/cleanup/verify_post_cleanup.py`)
- **Command**: `.\venv\Scripts\python.exe results\cleanup\verify_post_cleanup.py`
- **Result**: **`6 / 6 Checks PASSED`** (`Exit Code: 0`)
  - `[Check 1] Flask App Startup & Dashboard Pages`: `/login` (`200`), `/` (`200`), all 4 screen containers (`#screen-1` .. `#screen-4`) present.
  - `[Check 2] Static Assets & Results Plots`: `/static/css/styles.css` (`200`), `/static/js/app.js` (`200`), `/static/img/detected_face.jpg` (`200`), `/results/accuracy.png` (`200`), `/results/confusion_matrix.png` (`200`), `/results/training_loss.png` (`200`), `/results/validation_loss.png` (`200`), `/results/evaluation_metrics.json` (`200`).
  - `[Check 3] Core API Endpoints & Exact Dataset Counts`: `/api/training/status` verified `train=28,675`, `val=3,608`, `test=3,604`, `total=35,887`; `/api/training/quick_test` verified isolated to `results/quick_test/metrics.json`.
  - `[Check 4] Image Upload & Detection API`: Empty room returns `0` faces; malformed input returns `400`.
  - `[Check 5] Standalone presentation.html`: All 6 embedded asset references (`results/*.png` and `evidence/*.jpg`) exist on disk.
  - `[Check 6] Documentation & Batch Script Reference Check`: `0` broken local references across `START.bat`, `README.md`, `INSTALLATION.md`, `ARCHITECTURE.md`, `EVALUATION_REPORT.md`, and `presentation.html`.

---

## 8. Files Requiring Manual Review (`Category B`)

The following items were **preserved** during automated cleanup and are flagged for optional manual review:

1. **`venv_fer/` (`1,032.67 MB`, `29,892 files`)**:
   - **Why preserved**: Although `START.bat` and `validate.py` exclusively use `venv/` (Python `3.14.2`), `venv_fer/` (Python `3.12.10`) has `scikit-learn` and `matplotlib` installed, which are imported by `training/evaluate_model.py`.
   - **How to safely remove (`1.03 GB` savings)**: If you install `scikit-learn` and `matplotlib` into `venv/` (or do not plan to re-run `training/evaluate_model.py`), you can delete `venv_fer/` to recover **`1.03 GB`**.
2. **Root `yolov8n.pt` (`6.55 MB`) and `yolov8s.pt` (`22.59 MB`)**:
   - **Why preserved**: Listed in the repository structure diagram in `presentation.html:1000`.
   - **How to safely remove (`29.14 MB` savings)**: Can be archived if you only use `models/yolo26n.pt` and `yolo11s.pt`.

---

## 9. Rollback Instructions

Every quarantined file is stored in `E:\New folder (6)\SafeVision\cleanup_quarantine\` with its original relative path and SHA-256 hash recorded in `results/cleanup/cleanup_manifest.json`.

- **To preview what would be restored (dry-run)**:
  ```powershell
  .\venv\Scripts\python.exe results\cleanup\rollback_cleanup.py --dry-run
  ```
- **To restore all 79 quarantined files back to their original locations**:
  ```powershell
  .\venv\Scripts\python.exe results\cleanup\rollback_cleanup.py
  ```

---

## 10. Final Project Directory Summary

```text
SafeVision/
├── app.py                          # Primary Flask AI Command Center server
├── config.py                       # Runtime configuration manager
├── config.json                     # Active persisted configuration (cooldown = 6.0s)
├── validate.py                     # 49-check automated & hardware validation suite
├── START.bat                       # One-click Windows launcher
├── presentation.html               # Standalone FYP defense presentation deck
├── requirements.txt                # Canonical Python dependencies
├── README.md                       # Primary documentation
├── ARCHITECTURE.md                 # System architecture specification
├── INSTALLATION.md                 # Setup & verification guide
├── EVALUATION_REPORT.md            # Benchmark & evaluation documentation
├── AUDIT_REPORT.md                 # Technical audit report
├── inference/                      # Modular FER & YuNet face detection package
│   ├── __init__.py
│   ├── emotion_detector.py
│   ├── face_detector.py
│   ├── preprocess.py
│   └── realtime_webcam.py
├── utils/                          # Core vision, tracking, pose, and logging modules
│   ├── __init__.py
│   ├── camera.py
│   ├── dataset_Inspector.py
│   ├── Drawing.py
│   ├── logger.py
│   ├── models.py
│   ├── schemas.py
│   └── tracker.py
├── training/                       # Dataset verification, training & evaluation scripts
│   ├── __init__.py
│   ├── evaluate_model.py
│   ├── train_model.py
│   └── verify_dataset.py
├── templates/                      # Flask Jinja2 HTML templates
│   ├── index.html                  # 4-screen AI Command Center HUD
│   ├── login.html                  # Operator authentication screen
│   └── cctv_dashboard.html         # Standalone multimodal prototype template
├── static/                         # Frontend CSS, JS, and active fallback image
│   ├── css/styles.css
│   ├── js/app.js
│   └── img/detected_face.jpg
├── models/                         # Official model checkpoints & backups
│   ├── best_model.pt               # Trained YOLOv8n-cls FER checkpoint (71.23% acc)
│   ├── best_model_original_backup.pt
│   ├── yolo26n.pt                  # YOLOv26n object detector
│   ├── yolo26n-pose.pt             # YOLOv26n-pose 17-keypoint estimator
│   ├── face_detection_yunet_2023mar.onnx
│   └── ... (multimodal checkpoints & cls_runs/)
├── dataset/                        # Facial emotion dataset (28,675 train / 3,608 val / 3,604 test)
├── results/                        # Official evaluation metrics, plots & audit reports
│   ├── evaluation_metrics.json
│   ├── classification_report.txt
│   ├── dataset_report.txt
│   ├── training_history.json
│   ├── accuracy.png
│   ├── confusion_matrix.png
│   ├── training_loss.png
│   ├── validation_loss.png
│   ├── quick_test/                 # Isolated quick-test sandbox outputs
│   ├── phase3/                     # Phase 3 real-world reliability suite & benchmarks
│   └── cleanup/                    # Cleanup manifest, report, verification & rollback scripts
├── backups/                        # Phase 2 & Phase 3 source backups
├── evidence/                       # Real alert snapshot images
├── recordings/                     # Recorded MP4 evidence clips
├── logs/                           # System log & events.csv
└── cleanup_quarantine/             # Safely quarantined Category A files (79 files, 2.55 MB)
```
