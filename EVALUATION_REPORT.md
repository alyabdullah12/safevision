# Multimodal Video Surveillance System Evaluation Report

- **Evaluation Date**: 2026-09-13 13:23:34
- **Execution Hardware**: `cpu`
- **Dataset Splits**: 70% Train / 15% Val / 15% Test (Zero-leakage seed partitioning)

## 1. Modular Performance Summary

| Module | Classes | Overall Accuracy | Macro Precision | Macro Recall | Macro F1 | Latency (ms) | Sustained FPS |
|---|---|---|---|---|---|---|---|
| `action_recognition` | 30 | 9.1% | 0.052 | 0.093 | 0.057 | 30.71 ms | 32.6 FPS |
| `facial_expression` | 10 | 27.8% | 0.183 | 0.306 | 0.197 | 16.19 ms | 61.8 FPS |
| `scene_understanding` | 10 | 63.5% | 0.567 | 0.545 | 0.502 | 25.89 ms | 38.6 FPS |
| `object_classification` | 10 | 31.8% | 0.146 | 0.255 | 0.180 | 19.07 ms | 52.4 FPS |
| `temporal_behavior` | 8 | 100.0% | 1.000 | 1.000 | 1.000 | 3.85 ms | 259.5 FPS |

## 2. Action Recognition (30 Classes: 10 Normal + 20 Abnormal)

| Class Name | Test Samples | Accuracy / Recall | Precision | F1-Score | FPR | FNR |
|---|---|---|---|---|---|---|
| `standing` | 16 | 0.0% | 0.000 | 0.000 | 0.0030 | 1.0000 |
| `walking` | 12 | 16.7% | 0.065 | 0.093 | 0.0853 | 0.8333 |
| `sitting` | 8 | 12.5% | 0.050 | 0.071 | 0.0552 | 0.8750 |
| `reading` | 0 | 0.0% | 0.000 | 0.000 | 0.1619 | 0.0000 |
| `using_laptop` | 12 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `using_phone` | 22 | 0.0% | 0.000 | 0.000 | 0.0121 | 1.0000 |
| `talking` | 18 | 11.1% | 0.054 | 0.073 | 0.1048 | 0.8889 |
| `drinking` | 16 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `eating` | 8 | 12.5% | 0.200 | 0.154 | 0.0116 | 0.8750 |
| `sleeping` | 12 | 41.7% | 0.147 | 0.217 | 0.0853 | 0.5833 |
| `falling` | 12 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `fighting` | 12 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `running` | 16 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `lying_on_floor` | 12 | 16.7% | 0.400 | 0.235 | 0.0088 | 0.8333 |
| `pushing` | 8 | 0.0% | 0.000 | 0.000 | 0.0087 | 1.0000 |
| `hitting` | 20 | 30.0% | 0.316 | 0.308 | 0.0392 | 0.7000 |
| `chasing` | 4 | 0.0% | 0.000 | 0.000 | 0.0057 | 1.0000 |
| `throwing_object` | 12 | 0.0% | 0.000 | 0.000 | 0.0294 | 1.0000 |
| `breaking_object` | 4 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `sudden_collapse` | 28 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `crawling` | 20 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `jumping` | 6 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `climbing` | 0 | 0.0% | 0.000 | 0.000 | 0.0256 | 0.0000 |
| `restricted_area` | 20 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `trespassing` | 8 | 100.0% | 0.229 | 0.372 | 0.0785 | 0.0000 |
| `aggressive_movement` | 4 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `stealing` | 6 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `snatching` | 12 | 0.0% | 0.000 | 0.000 | 0.0000 | 1.0000 |
| `vandalism` | 16 | 25.0% | 0.068 | 0.107 | 0.1637 | 0.7500 |
| `person_in_distress` | 8 | 12.5% | 0.048 | 0.069 | 0.0581 | 0.8750 |

## 3. Facial Expression Recognition (10 Classes with Unknown Gate)

| Expression | Test Samples | Accuracy / Recall | Precision | F1-Score | FPR |
|---|---|---|---|---|---|
| `neutral` | 16 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `happy` | 8 | 100.0% | 0.118 | 0.210 | 0.6000 |
| `sad` | 8 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `angry` | 8 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `fear` | 12 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `surprise` | 12 | 75.0% | 0.474 | 0.581 | 0.1042 |
| `disgust` | 4 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `distress` | 16 | 0.0% | 0.000 | 0.000 | 0.0000 |
| `confused` | 16 | 31.2% | 0.625 | 0.417 | 0.0326 |
| `unknown` | 8 | 100.0% | 0.615 | 0.762 | 0.0500 |

## 4. Ethical Safeguards & Safety Verification

- **Facial Expression Gate**: Expression recognition is strictly secondary (capped at 5% risk weight). Faces that are blurred, smaller than 32px, or occluded are routed to `Unknown` with 0% risk contribution.
- **False Positive Reduction**: Running in a sports/normal corridor is contextually attenuated; lying on the floor in private quarters does not trigger an intrusion alarm; angry facial expressions without physical altercations contribute 0%.
- **Neutral Terminology**: Alerts strictly use `Potentially abnormal activity detected` instead of discriminatory criminal accusations.
