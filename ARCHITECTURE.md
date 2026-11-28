# SafeVision: Multimodal Surveillance & Abnormal-Activity Detection System Architecture

## 1. System Philosophy & Ethical Foundation

SafeVision is a research-grade video surveillance system designed to detect observable safety events and abnormal physical activities without making demographic, facial, or identity-based judgements.

Traditional "AI surveillance" often attempts to infer dangerousness from a person's facial expression, race, or clothing. **SafeVision strictly prohibits this.** Its architecture guarantees that:
- Facial expression is **never** the primary reason for an alert (capped at a maximum 5% supporting weight).
- If a face is occluded, turned away, blurred, or smaller than 32x32 pixels, the facial module outputs **"Unknown"** with 0% risk contribution. Predictions are never forced.
- Physical behavior, temporal movement dynamics, environmental context, and object interactions form the overwhelming basis of risk scoring.

---

## 2. End-to-End System Pipeline

```mermaid
flowchart TD
    subgraph Input Layer
        VideoFeed["Surveillance Video / Live Camera (640x480)"]
    end

    subgraph Detection & Extraction Layer
        PoseEstimator["YOLOv11-Pose (17 COCO Keypoints)"]
        ObjectDetector["YOLOv11 Object Detector + ObjectNet (10 Classes)"]
        SceneClassifier["SurveillanceSceneNet (10 Environment Classes)"]
    end

    subgraph Multi-Person Tracking Layer
        ByteTrack["Multi-Person Tracker (ByteTrack)"]
        PersonState["Temporal State Buffer (T=16 Frames / Person)"]
    end

    subgraph Feature Extraction & Quality Gating Layer
        FaceGate{"Ethical Face Quality Gate\n(Size >= 32px, Blur >= 40, Angle <= 45°)"}
        ExprNet["SurveillanceExpressionNet (10 Classes)"]
        ExprUnknown["Expression: Unknown (0% Weight)"]
        ActionNet["SurveillanceActionNet (30 Classes: 10 Normal + 20 Abnormal)"]
        Kinematics["Kinematics: Velocity, Acceleration & Aspect Ratio"]
        TemporalGRU["TemporalBehaviorGRU (Sequence Trajectory Model)"]
    end

    subgraph Multi-Modal Fusion & Disambiguation Layer
        Fusion["Multi-Modal Fusion Engine"]
        FPReduction["Contextual False-Positive Reduction Rules"]
    end

    subgraph Transparent Risk Scoring Layer
        ScoringEngine["Transparent Risk Scoring Engine (0 to 100)"]
        XAI["Explainable AI Rationale Generator"]
    end

    subgraph Presentation & Control Layer
        Dashboard["Real-Time CCTV Command Center Dashboard"]
        AuditTrail["Timestamped Event Audit Log & Evidence Storage"]
    end

    VideoFeed --> PoseEstimator
    VideoFeed --> ObjectDetector
    VideoFeed --> SceneClassifier

    PoseEstimator --> ByteTrack
    ByteTrack --> PersonState

    PersonState --> FaceGate
    FaceGate -->|Passed| ExprNet
    FaceGate -->|Failed / Low Quality| ExprUnknown

    PersonState --> ActionNet
    PersonState --> Kinematics
    Kinematics --> TemporalGRU

    ObjectDetector --> Fusion
    SceneClassifier --> Fusion
    ExprNet --> Fusion
    ExprUnknown --> Fusion
    ActionNet --> Fusion
    TemporalGRU --> Fusion

    Fusion --> FPReduction
    FPReduction --> ScoringEngine
    ScoringEngine --> XAI
    XAI --> Dashboard
    XAI --> AuditTrail
```

---

## 3. Modular Deep Learning Components

| Component | Model Architecture | Input Shape | Classes / Output | Function |
|---|---|---|---|---|
| **Pose & Tracking** | YOLOv11-Pose + ByteTrack | `384x384x3` | 17 COCO Keypoints + Track IDs | Multi-person detection & anatomical keypoint tracking |
| **Object Detection** | YOLOv11n + SurveillanceObjectNet | `384x384x3` / `128x128x3` | 10 Surveillance Objects | Detects laptop, phone, shoes, chair, table, bag, book, bottle, cup, backpack |
| **Action Recognition** | SurveillanceActionNet (ConvNet) | `160x160x3` | 30 Action Classes (10 Normal + 20 Abnormal) | Classifies physical human action from person bounding box crop |
| **Scene Understanding** | SurveillanceSceneNet (ConvNet) | `160x160x3` | 10 Environment Classes | Identifies environmental context (restricted area, door, crowd, etc.) |
| **Facial Expression** | SurveillanceExpressionNet (ConvNet) | `112x112x3` | 10 Expression Classes + Unknown | Evaluates facial expression if and only if face passes sharpness and scale checks |
| **Temporal Trajectory** | TemporalBehaviorGRU (Bi-GRU) | `(B, 16, 24)` | 8 Motion Trajectory Classes | Sequence model over sliding window of velocity, collapse jerk, posture |

---

## 4. Transparent Risk Scoring Formula

The system risk score $R \in [0, 100]$ is computed as a weighted sum of independent signals:

$$R = 0.35 \times S_{\text{action}} + 0.25 \times S_{\text{temporal}} + 0.15 \times S_{\text{scene}} + 0.10 \times S_{\text{movement}} + 0.10 \times S_{\text{object}} + 0.05 \times S_{\text{expression}}$$

### Risk Categories:
- **$0 \le R \le 30$**: **Normal Activity** (Green HUD)
- **$31 \le R \le 60$**: **Attention Required** (Yellow HUD)
- **$61 \le R \le 80$**: **Suspicious Activity** (Orange HUD)
- **$81 \le R \le 100$**: **High-Risk Activity** (Red HUD)

### Contextual False-Positive Reduction Rules:
1. **Running Attenuation**: Running in an open corridor or sports field attenuates action risk by 65%. Running inside a restricted zone with acceleration triggers an alert.
2. **Resting Posture vs. Collapse**: Lying on the floor in a domestic or resting environment is contextually suppressed. Collapsing from standing with sudden vertical acceleration ($v_y > 120\text{ px/s}$) triggers an immediate Distress alert.
3. **Facial Expression Isolation**: Facial expressions of anger, sadness, or fear in the absence of physical aggression or distress contribute **0%** to the risk score.
4. **Attended vs. Unattended Objects**: Bags carried by an owner contribute 0%; bags left behind with no owner within 95 pixels trigger an environmental safety notification.
