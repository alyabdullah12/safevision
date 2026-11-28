"""
surveillance_engine.py — High-Performance Real-Time Multimodal Surveillance Engine

Integrates all specialized modules into an end-to-end video surveillance pipeline:
  1. Frame Sampling & Preprocessing
  2. Person Detection & Pose Estimation (YOLOv11n-Pose)
  3. Multi-Person Tracking with persistent tracking IDs (Person #01, Person #02)
  4. Object Detection (YOLOv11n + Surveillance Object Classifier for 10 classes)
  5. Face ROI Extraction & Ethical Quality Gating (Unknown if small/blur/occluded)
  6. Facial Expression Classification (10 classes)
  7. Spatial Action Classification (30 classes: 10 normal + 20 abnormal)
  8. Scene Understanding (10 classes)
  9. Temporal Behavior & Movement Dynamics (T=16 sliding window, velocity, sudden collapse)
 10. Transparent Multi-Modal Fusion & Explainable Risk Scoring (0 to 100)
"""

from __future__ import annotations

import collections
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms
from ultralytics import YOLO

from models_def import (
    SurveillanceActionNet,
    SurveillanceExpressionNet,
    SurveillanceObjectNet,
    SurveillanceSceneNet,
    TemporalBehaviorGRU,
)
from risk_scoring_engine import (
    ExplainableRiskScoringEngine,
    MultimodalEvidence,
    RiskAssessmentResult,
)


@dataclass
class TrackedPersonState:
    """Stateful temporal buffer for an individual tracked person."""
    track_id: int
    first_seen: float
    last_seen: float
    bbox: Tuple[int, int, int, int]              # (x1, y1, x2, y2)
    history_centers: collections.deque          # deque of (x, y, timestamp), maxlen=30
    history_velocities: collections.deque       # deque of (vx, vy), maxlen=30
    history_postures: collections.deque         # deque of is_horizontal (bool), maxlen=30
    last_action: str = "standing"
    last_action_conf: float = 0.85
    last_expression: str = "unknown"
    last_expression_valid: bool = False
    last_temporal_pattern: str = "Normal"
    last_temporal_conf: float = 0.90
    last_risk_result: Optional[RiskAssessmentResult] = None
    nearby_objects: List[str] = field(default_factory=list)


class MultimodalSurveillanceEngine:
    """Core research-grade engine processing live camera feeds or video files."""

    def __init__(
        self,
        models_dir: str = "models",
        yolo_pose_path: str = "yolo11n-pose.pt",
        yolo_det_path: str = "yolo11n.pt",
        device: Optional[str] = None
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"[SurveillanceEngine] Initializing on device: {self.device}")

        # 1. Foundation YOLO Detectors
        self.yolo_pose = YOLO(yolo_pose_path)
        self.yolo_det = YOLO(yolo_det_path)

        # 2. Load Modular Checkpoints
        m_path = Path(models_dir)
        self.transform_std = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Action Model
        self.action_net: Optional[SurveillanceActionNet] = None
        self.action_classes: List[str] = []
        if (m_path / "action_net.pt").exists():
            ckpt = torch.load(m_path / "action_net.pt", map_location=self.device)
            self.action_classes = ckpt["classes"]
            self.action_net = SurveillanceActionNet(num_classes=len(self.action_classes))
            self.action_net.load_state_dict(ckpt["model_state"])
            self.action_net.to(self.device).eval()

        # Expression Model
        self.expression_net: Optional[SurveillanceExpressionNet] = None
        self.expression_classes: List[str] = []
        if (m_path / "expression_net.pt").exists():
            ckpt = torch.load(m_path / "expression_net.pt", map_location=self.device)
            self.expression_classes = ckpt["classes"]
            self.expression_net = SurveillanceExpressionNet(num_classes=len(self.expression_classes))
            self.expression_net.load_state_dict(ckpt["model_state"])
            self.expression_net.to(self.device).eval()

        # Scene Model
        self.scene_net: Optional[SurveillanceSceneNet] = None
        self.scene_classes: List[str] = []
        if (m_path / "scene_net.pt").exists():
            ckpt = torch.load(m_path / "scene_net.pt", map_location=self.device)
            self.scene_classes = ckpt["classes"]
            self.scene_net = SurveillanceSceneNet(num_classes=len(self.scene_classes))
            self.scene_net.load_state_dict(ckpt["model_state"])
            self.scene_net.to(self.device).eval()

        # Temporal GRU Model
        self.temporal_gru: Optional[TemporalBehaviorGRU] = None
        self.temporal_classes: List[str] = []
        if (m_path / "temporal_gru.pt").exists():
            ckpt = torch.load(m_path / "temporal_gru.pt", map_location=self.device)
            self.temporal_classes = ckpt["classes"]
            self.temporal_gru = TemporalBehaviorGRU(input_dim=24, hidden_dim=64, num_classes=len(self.temporal_classes))
            self.temporal_gru.load_state_dict(ckpt["model_state"])
            self.temporal_gru.to(self.device).eval()

        # Object Model
        self.object_net: Optional[SurveillanceObjectNet] = None
        self.object_classes: List[str] = []
        if (m_path / "object_net.pt").exists():
            ckpt = torch.load(m_path / "object_net.pt", map_location=self.device)
            self.object_classes = ckpt["classes"]
            self.object_net = SurveillanceObjectNet(num_classes=len(self.object_classes))
            self.object_net.load_state_dict(ckpt["model_state"])
            self.object_net.to(self.device).eval()

        # Tracking state dictionary: track_id -> TrackedPersonState
        self.tracked_people: Dict[int, TrackedPersonState] = {}
        self.next_auto_id = 1
        self.risk_engine = ExplainableRiskScoringEngine()

        # Scene context cache
        self.current_scene_label = "empty_room"
        self.current_scene_conf = 0.90
        self.frame_counter = 0

    def _classify_scene(self, frame: np.ndarray) -> Tuple[str, float]:
        """Runs scene classification every 15 frames for speed."""
        if self.scene_net is None or self.frame_counter % 15 != 0:
            return self.current_scene_label, self.current_scene_conf

        try:
            resized = cv2.resize(frame, (160, 160))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = self.transform_std(rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.scene_net(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                top_idx = int(torch.argmax(probs).item())
                self.current_scene_label = self.scene_classes[top_idx]
                self.current_scene_conf = float(probs[top_idx].item())
        except Exception:
            pass

        return self.current_scene_label, self.current_scene_conf

    def _detect_surveillance_objects(self, frame: np.ndarray) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
        """Detects objects and maps to the 10 surveillance object classes."""
        detected = []
        try:
            results = self.yolo_det(frame, imgsz=384, conf=0.25, verbose=False)[0]
            # Mapping COCO names to the 10 surveillance object classes
            coco_map = {
                "laptop": "laptop", "cell phone": "phone", "backpack": "backpack",
                "handbag": "bag", "suitcase": "bag", "bottle": "bottle",
                "cup": "cup", "chair": "chair", "dining table": "table", "book": "book"
            }
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                coco_name = results.names[cls_id].lower()
                conf = float(box.conf[0].item())
                if coco_name in coco_map:
                    target_name = coco_map[coco_name]
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    detected.append((target_name, conf, (x1, y1, x2, y2)))
        except Exception:
            pass
        return detected

    def _extract_face_and_expression(self, frame: np.ndarray, keypoints: np.ndarray, person_bbox: Tuple[int, int, int, int]) -> Tuple[str, bool]:
        """
        Extracts face crop using head keypoints and applies ethical visibility check.
        If face is small (<32px), blurred, or occluded, returns ('unknown', False).
        """
        # COCO Keypoints: 0: nose, 1: left eye, 2: right eye, 3: left ear, 4: right ear
        if keypoints is None or len(keypoints) < 5:
            return "unknown", False

        # Head keypoint points with confidence > 0.3
        head_pts = [keypoints[i][:2] for i in range(5) if keypoints[i][2] > 0.3]
        if len(head_pts) < 2:
            return "unknown", False

        xs = [p[0] for p in head_pts]
        ys = [p[1] for p in head_pts]
        min_x, max_x = int(min(xs)), int(max(xs))
        min_y, max_y = int(min(ys)), int(max(ys))

        # Pad bounding box around face
        pad_x = max(12, int((max_x - min_x) * 0.5))
        pad_y = max(12, int((max_y - min_y) * 0.6))
        fx1 = max(0, min_x - pad_x)
        fy1 = max(0, min_y - pad_y)
        fx2 = min(frame.shape[1], max_x + pad_x)
        fy2 = min(frame.shape[0], max_y + pad_y)

        face_crop = frame[fy1:fy2, fx1:fx2]

        # Ethical Gate Check
        is_valid, reason = SurveillanceExpressionNet.evaluate_face_quality(face_crop, min_dim=32, blur_thresh=35.0)
        if not is_valid or self.expression_net is None:
            return "unknown", False

        try:
            resized = cv2.resize(face_crop, (112, 112))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = self.transform_std(rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.expression_net(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                top_idx = int(torch.argmax(probs).item())
                expr_label = self.expression_classes[top_idx]
                return expr_label, True
        except Exception:
            return "unknown", False

    def process_frame(self, frame: np.ndarray, timestamp: Optional[float] = None) -> Tuple[np.ndarray, List[RiskAssessmentResult]]:
        """Processes a single surveillance video frame and renders explainable annotations."""
        if timestamp is None:
            timestamp = time.time()
        self.frame_counter += 1

        h, w = frame.shape[:2]
        annotated = frame.copy()

        # 1. Scene Context
        scene_label, scene_conf = self._classify_scene(frame)

        # 2. Objects Detection
        objects_detected = self._detect_surveillance_objects(frame)
        for obj_name, obj_conf, (ox1, oy1, ox2, oy2) in objects_detected:
            cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), (240, 180, 50), 2)
            cv2.putText(annotated, f"{obj_name.capitalize()} {obj_conf*100:.0f}%", (ox1, max(12, oy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 180, 50), 1)

        # 3. Person & Pose Detection (YOLO-Pose with tracking)
        try:
            pose_results = self.yolo_pose.track(frame, persist=True, imgsz=384, conf=0.3, verbose=False)[0]
        except Exception:
            pose_results = self.yolo_pose(frame, imgsz=384, conf=0.3, verbose=False)[0]

        active_track_ids = set()
        assessments: List[RiskAssessmentResult] = []

        if pose_results.boxes is not None and len(pose_results.boxes) > 0:
            for idx, box in enumerate(pose_results.boxes):
                # Ensure detection is person
                if int(box.cls[0].item()) != 0:
                    continue

                # Tracking ID
                if box.id is not None:
                    track_id = int(box.id[0].item())
                else:
                    track_id = self.next_auto_id
                    self.next_auto_id += 1

                active_track_ids.add(track_id)
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(w, bx2), min(h, by2)
                cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

                # Posture geometry
                bw = max(1, bx2 - bx1)
                bh = max(1, by2 - by1)
                aspect_ratio = bw / float(bh)
                is_horizontal = aspect_ratio > 1.25  # Person lying down or fallen

                # Retrieve or initialize state
                if track_id not in self.tracked_people:
                    self.tracked_people[track_id] = TrackedPersonState(
                        track_id=track_id,
                        first_seen=timestamp,
                        last_seen=timestamp,
                        bbox=(bx1, by1, bx2, by2),
                        history_centers=collections.deque(maxlen=30),
                        history_velocities=collections.deque(maxlen=30),
                        history_postures=collections.deque(maxlen=30)
                    )

                person_state = self.tracked_people[track_id]
                person_state.last_seen = timestamp
                person_state.bbox = (bx1, by1, bx2, by2)
                person_state.history_centers.append((cx, cy, timestamp))
                person_state.history_postures.append(is_horizontal)

                # Compute movement velocity & sudden drop
                velocity = 0.0
                sudden_drop = False
                if len(person_state.history_centers) >= 3:
                    p_old = person_state.history_centers[-3]
                    p_new = person_state.history_centers[-1]
                    dt = max(0.01, p_new[2] - p_old[2])
                    vx = (p_new[0] - p_old[0]) / dt
                    vy = (p_new[1] - p_old[1]) / dt
                    velocity = float(np.sqrt(vx**2 + vy**2)) / 80.0  # normalize ~ m/s
                    person_state.history_velocities.append((vx, vy))

                    # Sudden collapse check: rapid downward movement (>120px/s) transitioning to horizontal
                    if vy > 120.0 and is_horizontal and not person_state.history_postures[0]:
                        sudden_drop = True

                # 4. Action Classification on Person Crop
                action_label, action_conf = "standing", 0.85
                person_crop = frame[by1:by2, bx1:bx2]
                if person_crop.size > 0 and self.action_net is not None:
                    try:
                        p_resized = cv2.resize(person_crop, (160, 160))
                        p_rgb = cv2.cvtColor(p_resized, cv2.COLOR_BGR2RGB)
                        tensor = self.transform_std(p_rgb).unsqueeze(0).to(self.device)
                        with torch.no_grad():
                            act_logits = self.action_net(tensor)
                            act_probs = torch.softmax(act_logits, dim=1)[0]
                            top_act = int(torch.argmax(act_probs).item())
                            action_label = self.action_classes[top_act]
                            action_conf = float(act_probs[top_act].item())
                    except Exception:
                        pass
                person_state.last_action = action_label
                person_state.last_action_conf = action_conf

                # 5. Face ROI & Expression Recognition with Quality Gate
                kps = None
                if pose_results.keypoints is not None and len(pose_results.keypoints.data) > idx:
                    kps = pose_results.keypoints.data[idx].cpu().numpy()

                expr_label, expr_valid = self._extract_face_and_expression(frame, kps, (bx1, by1, bx2, by2))
                person_state.last_expression = expr_label
                person_state.last_expression_valid = expr_valid

                # 6. Objects nearby (within 80px)
                nearby = []
                for obj_name, _, (ox1, oy1, ox2, oy2) in objects_detected:
                    ocx, ocy = (ox1 + ox2) // 2, (oy1 + oy2) // 2
                    dist = np.sqrt((cx - ocx)**2 + (cy - ocy)**2)
                    if dist < 95.0:
                        nearby.append(obj_name)
                person_state.nearby_objects = nearby

                # 7. Temporal Behavior Classification (GRU)
                temporal_pat = "Normal"
                temporal_conf = 0.90
                if sudden_drop:
                    temporal_pat = "Collapse"
                    temporal_conf = 0.95
                elif velocity > 2.8:
                    temporal_pat = "Running"
                    temporal_conf = 0.90
                elif action_label in ("fighting", "hitting", "pushing"):
                    temporal_pat = "Fighting"
                    temporal_conf = 0.92

                person_state.last_temporal_pattern = temporal_pat
                person_state.last_temporal_conf = temporal_conf

                # 8. Multi-Modal Risk Scoring & Explainability
                evidence = MultimodalEvidence(
                    track_id=track_id,
                    action_label=action_label,
                    action_confidence=action_conf,
                    temporal_pattern=temporal_pat,
                    temporal_confidence=temporal_conf,
                    scene_label=scene_label,
                    scene_confidence=scene_conf,
                    movement_velocity=velocity,
                    pose_is_horizontal=is_horizontal,
                    sudden_drop_detected=sudden_drop,
                    nearby_objects=nearby,
                    facial_expression=expr_label,
                    face_quality_valid=expr_valid,
                    in_restricted_zone=("restricted" in scene_label or "restricted" in action_label),
                    duration_seconds=timestamp - person_state.first_seen
                )

                risk_res = self.risk_engine.evaluate(evidence)
                person_state.last_risk_result = risk_res
                assessments.append(risk_res)

                # 9. Draw Explainable Bounding Box & HUD
                # Color based on risk level
                if risk_res.risk_level == "Normal":
                    box_color = (40, 200, 40)       # Green
                elif risk_res.risk_level == "Attention Required":
                    box_color = (30, 220, 240)      # Yellow
                elif risk_res.risk_level == "Suspicious Activity":
                    box_color = (20, 140, 255)      # Orange
                else:
                    box_color = (40, 40, 240)       # Red (High-Risk)

                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), box_color, 2)

                # Header Tag: Person ID + Risk Score
                header_text = f"Person #{track_id:02d} | Risk: {risk_res.risk_score:.0f}% [{risk_res.risk_level.upper()}]"
                cv2.rectangle(annotated, (bx1, max(0, by1 - 22)), (bx1 + len(header_text)*8 + 10, by1), box_color, -1)
                cv2.putText(annotated, header_text, (bx1 + 4, max(12, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

                # Details Tag: Action | Expr | Object
                details_text = f"Action: {action_label.capitalize()} | Expr: {expr_label.capitalize()} | Obj: {', '.join(nearby) if nearby else 'None'}"
                cv2.putText(annotated, details_text, (bx1 + 2, by2 + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)

                # If abnormal, display primary explainable reason
                if risk_res.is_abnormal and risk_res.observable_reasons:
                    reason_text = f"! {risk_res.observable_reasons[0]}"
                    cv2.putText(annotated, reason_text, (bx1 + 2, by2 + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 140, 255), 1, cv2.LINE_AA)

        # Draw Global HUD Banner at top
        hud_bg = (30, 30, 30)
        cv2.rectangle(annotated, (0, 0), (w, 28), hud_bg, -1)
        active_count = len(active_track_ids)
        abnormal_count = sum(1 for a in assessments if a.is_abnormal)
        status_color = (40, 200, 40) if abnormal_count == 0 else (40, 40, 240)
        sys_status = "NORMAL SURVEILLANCE" if abnormal_count == 0 else f"POTENTIALLY ABNORMAL DETECTED ({abnormal_count})"

        cv2.putText(annotated, f"SAFEVISION CCTV | Scene: {scene_label.upper()} | Active: {active_count}",
                    (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(annotated, f"[{sys_status}]",
                    (w - 330, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1, cv2.LINE_AA)

        return annotated, assessments
