"""
utils/models.py — Modular multi-model detection and pose factory.

Supports multiple detector families without forcing every model to do every task.
Core app remains stable if optional dependencies are missing.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config

# ---------------------------------------------------------------------------
# Optional imports — never crash the core app
# ---------------------------------------------------------------------------
_ULTRALYTICS = None
_TORCHVISION = None
_MEDIAPIPE = None
_TORCH = None

try:
    from ultralytics import YOLO
    _ULTRALYTICS = True
except Exception:
    _ULTRALYTICS = False

try:
    import torch
    import torchvision
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn,
        ssdlite320_mobilenet_v3_large,
        FasterRCNN_ResNet50_FPN_Weights,
        SSDLite320_MobileNet_V3_Large_Weights,
    )
    _TORCH = True
    _TORCHVISION = True
except Exception:
    _TORCHVISION = False

try:
    import mediapipe as mp
    _MEDIAPIPE = True
except Exception:
    _MEDIAPIPE = False


# COCO class names subset useful for security (index -> name)
COCO_NAMES = {
    0: "person",
    24: "backpack",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    43: "knife",
    44: "spoon",
    46: "banana",
    47: "apple",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    73: "book",
    76: "scissors",
}


class DetectionResult:
    """Normalized detection output for any backend."""

    def __init__(
        self,
        boxes: List[List[float]],
        scores: List[float],
        class_ids: List[int],
        class_names: List[str],
        track_ids: Optional[List[int]] = None,
        keypoints: Optional[List[Any]] = None,
        inference_ms: float = 0.0,
    ):
        self.boxes = boxes          # [x1,y1,x2,y2]
        self.scores = scores
        self.class_ids = class_ids
        self.class_names = class_names
        self.track_ids = track_ids or [None] * len(boxes)
        self.keypoints = keypoints  # optional pose
        self.inference_ms = inference_ms


class BaseDetector:
    name = "base"
    model_type = "detection"
    available = False
    reason = "not implemented"

    def __init__(self):
        self.loaded = False
        self.last_inference_ms = 0.0

    def load(self) -> bool:
        return False

    def predict(self, frame: np.ndarray, conf: float = 0.35) -> DetectionResult:
        return DetectionResult([], [], [], [], inference_ms=0.0)

    def status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.model_type,
            "available": self.available,
            "loaded": self.loaded,
            "reason": self.reason if not self.available else "ok",
            "last_inference_ms": self.last_inference_ms,
        }


class YOLODetector(BaseDetector):
    """Ultralytics YOLO11 / RT-DETR family."""

    def __init__(self, weights: str, name: str, task: str = "detect"):
        super().__init__()
        self.weights = weights
        self.name = name
        self.model_type = "detection" if task == "detect" else task
        self.task = task
        self.model = None
        self.available = bool(_ULTRALYTICS)
        if not self.available:
            self.reason = "ultralytics not installed"

    def load(self) -> bool:
        if not _ULTRALYTICS:
            return False
        try:
            path = self.weights
            if not os.path.isabs(path):
                path = os.path.join(config.PROJECT_ROOT, path)
            if not os.path.isfile(path):
                # try download / default
                path = self.weights
            self.model = YOLO(path)
            self.loaded = True
            self.reason = "ok"
            return True
        except Exception as e:
            self.reason = str(e)[:120]
            self.loaded = False
            return False

    def predict(self, frame: np.ndarray, conf: float = 0.35) -> DetectionResult:
        if not self.loaded or self.model is None:
            return DetectionResult([], [], [], [], inference_ms=0.0)
        t0 = time.perf_counter()
        try:
            results = self.model.predict(
                frame, conf=conf, verbose=False, imgsz=getattr(config.CFG, "IMGSZ", 416)
            )
            ms = (time.perf_counter() - t0) * 1000
            self.last_inference_ms = ms
            boxes, scores, cids, names, tids, kps = [], [], [], [], [], []
            if results and len(results) > 0:
                r = results[0]
                if r.boxes is not None and len(r.boxes) > 0:
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    cls = r.boxes.cls.cpu().numpy().astype(int)
                    if r.boxes.id is not None:
                        ids = r.boxes.id.cpu().numpy().astype(int)
                    else:
                        ids = [None] * len(xyxy)
                    for i in range(len(xyxy)):
                        boxes.append(xyxy[i].tolist())
                        scores.append(float(confs[i]))
                        cids.append(int(cls[i]))
                        names.append(r.names.get(int(cls[i]), str(cls[i])))
                        tids.append(ids[i] if ids[i] is not None else None)
                if hasattr(r, "keypoints") and r.keypoints is not None:
                    kps = r.keypoints.data.cpu().numpy().tolist() if r.keypoints.data is not None else []
            return DetectionResult(boxes, scores, cids, names, tids, kps, ms)
        except Exception:
            return DetectionResult([], [], [], [], inference_ms=(time.perf_counter() - t0) * 1000)


class TorchvisionDetector(BaseDetector):
    """Faster R-CNN or SSD MobileNet via torchvision."""

    def __init__(self, kind: str = "fasterrcnn"):
        super().__init__()
        self.kind = kind
        self.name = "Faster R-CNN" if kind == "fasterrcnn" else "SSD MobileNet"
        self.model = None
        self.available = bool(_TORCHVISION)
        if not self.available:
            self.reason = "torchvision not installed"
        self.device = "cpu"

    def load(self) -> bool:
        if not _TORCHVISION:
            return False
        try:
            if self.kind == "fasterrcnn":
                weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
                self.model = fasterrcnn_resnet50_fpn(weights=weights)
            else:
                weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
                self.model = ssdlite320_mobilenet_v3_large(weights=weights)
            self.model.eval()
            self.model.to(self.device)
            self.loaded = True
            self.reason = "ok"
            return True
        except Exception as e:
            self.reason = str(e)[:120]
            return False

    def predict(self, frame: np.ndarray, conf: float = 0.35) -> DetectionResult:
        if not self.loaded or self.model is None:
            return DetectionResult([], [], [], [], inference_ms=0.0)
        t0 = time.perf_counter()
        try:
            import torch
            from torchvision.transforms import functional as F
            # BGR -> RGB
            rgb = frame[:, :, ::-1].copy()
            img = F.to_tensor(rgb).to(self.device)
            with torch.no_grad():
                out = self.model([img])[0]
            ms = (time.perf_counter() - t0) * 1000
            self.last_inference_ms = ms
            boxes, scores, cids, names = [], [], [], []
            keep = out["scores"] >= conf
            for box, score, label in zip(
                out["boxes"][keep].cpu().numpy(),
                out["scores"][keep].cpu().numpy(),
                out["labels"][keep].cpu().numpy(),
            ):
                boxes.append(box.tolist())
                scores.append(float(score))
                cids.append(int(label))
                # torchvision COCO is 1-indexed
                names.append(COCO_NAMES.get(int(label) - 1, f"cls_{label}"))
            return DetectionResult(boxes, scores, cids, names, inference_ms=ms)
        except Exception:
            return DetectionResult([], [], [], [], inference_ms=(time.perf_counter() - t0) * 1000)


class PoseEstimator:
    """Pose models: YOLO-pose or MediaPipe."""

    def __init__(self, backend: str = "yolo"):
        self.backend = backend
        self.model = None
        self.loaded = False
        self.available = False
        self.reason = ""
        self.last_inference_ms = 0.0

    def load(self) -> bool:
        if self.backend == "yolo":
            if not _ULTRALYTICS:
                self.reason = "ultralytics missing"
                return False
            try:
                path = os.path.join(config.PROJECT_ROOT, "yolo11n-pose.pt")
                if not os.path.isfile(path):
                    path = "yolo11n-pose.pt"
                self.model = YOLO(path)
                self.loaded = True
                self.available = True
                self.reason = "ok"
                return True
            except Exception as e:
                self.reason = str(e)[:100]
                return False
        elif self.backend == "mediapipe":
            if not _MEDIAPIPE:
                self.reason = "mediapipe not installed"
                return False
            try:
                self.mp_pose = mp.solutions.pose
                self.model = self.mp_pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.5,
                )
                self.loaded = True
                self.available = True
                self.reason = "ok"
                return True
            except Exception as e:
                self.reason = str(e)[:100]
                return False
        self.reason = "unknown backend"
        return False

    def estimate(self, frame: np.ndarray) -> Tuple[List[Any], float]:
        """Return list of keypoints (or empty) and inference ms."""
        if not self.loaded:
            return [], 0.0
        t0 = time.perf_counter()
        try:
            if self.backend == "yolo":
                res = self.model.predict(frame, verbose=False, imgsz=320)
                kps = []
                if res and res[0].keypoints is not None:
                    kps = res[0].keypoints.data.cpu().numpy().tolist()
                ms = (time.perf_counter() - t0) * 1000
                self.last_inference_ms = ms
                return kps, ms
            elif self.backend == "mediapipe":
                rgb = frame[:, :, ::-1]
                results = self.model.process(rgb)
                kps = []
                if results.pose_landmarks:
                    h, w = frame.shape[:2]
                    lm = []
                    for p in results.pose_landmarks.landmark:
                        lm.append([p.x * w, p.y * h, p.visibility])
                    kps = [lm]
                ms = (time.perf_counter() - t0) * 1000
                self.last_inference_ms = ms
                return kps, ms
        except Exception:
            pass
        return [], (time.perf_counter() - t0) * 1000


# Registry of available detectors
def get_detector_registry() -> Dict[str, BaseDetector]:
    reg = {}
    # YOLO family
    for name, weights in [
        ("YOLO11n", "yolo11n.pt"),
        ("YOLO11s", "yolo11s.pt"),
        ("YOLO11m", "yolo11m.pt"),
        ("RT-DETR", "rtdetr-l.pt"),  # ultralytics RT-DETR
    ]:
        d = YOLODetector(weights, name)
        reg[name] = d
    # Torchvision
    reg["Faster R-CNN"] = TorchvisionDetector("fasterrcnn")
    reg["SSD MobileNet"] = TorchvisionDetector("ssd")
    # Placeholders for optional
    for name, reason in [
        ("EfficientDet", "optional package not integrated (compatibility)"),
        ("Grounding DINO", "optional; requires groundingdino + heavy deps"),
    ]:
        d = BaseDetector()
        d.name = name
        d.available = False
        d.reason = reason
        reg[name] = d
    return reg


def get_pose_registry() -> Dict[str, PoseEstimator]:
    return {
        "MoveNet/YOLO-Pose": PoseEstimator("yolo"),
        "MediaPipe": PoseEstimator("mediapipe"),
        "OFF": PoseEstimator("off"),
    }


# Global lazy registry
_DETECTORS: Optional[Dict[str, BaseDetector]] = None
_POSES: Optional[Dict[str, PoseEstimator]] = None
_CURRENT_DET: Optional[str] = None
_CURRENT_POSE: Optional[str] = None


def init_models(default_det: str = "YOLO11n", default_pose: str = "MoveNet/YOLO-Pose"):
    global _DETECTORS, _POSES, _CURRENT_DET, _CURRENT_POSE
    _DETECTORS = get_detector_registry()
    _POSES = get_pose_registry()
    _CURRENT_DET = default_det
    _CURRENT_POSE = default_pose
    # Preload default
    if default_det in _DETECTORS:
        _DETECTORS[default_det].load()
    if default_pose in _POSES and default_pose != "OFF":
        _POSES[default_pose].load()


def set_detection_model(name: str) -> Dict[str, Any]:
    global _CURRENT_DET
    if _DETECTORS is None:
        init_models()
    if name not in _DETECTORS:
        return {"ok": False, "error": f"Unknown model {name}"}
    det = _DETECTORS[name]
    if not det.available:
        return {"ok": False, "error": det.reason, "status": det.status()}
    ok = det.load()
    if ok:
        _CURRENT_DET = name
    return {"ok": ok, "status": det.status()}


def set_pose_model(name: str) -> Dict[str, Any]:
    global _CURRENT_POSE
    if _POSES is None:
        init_models()
    if name not in _POSES:
        return {"ok": False, "error": f"Unknown pose {name}"}
    if name == "OFF":
        _CURRENT_POSE = "OFF"
        return {"ok": True, "status": {"name": "OFF", "available": True}}
    p = _POSES[name]
    ok = p.load()
    if ok:
        _CURRENT_POSE = name
    return {"ok": ok, "status": {"name": name, "available": p.available, "reason": p.reason}}


def get_current_detector() -> Optional[BaseDetector]:
    if _DETECTORS is None:
        init_models()
    return _DETECTORS.get(_CURRENT_DET) if _CURRENT_DET else None


def get_current_pose() -> Optional[PoseEstimator]:
    if _POSES is None:
        init_models()
    if _CURRENT_POSE == "OFF":
        return None
    return _POSES.get(_CURRENT_POSE)


def list_models() -> Dict[str, Any]:
    if _DETECTORS is None:
        init_models()
    return {
        "detection": {k: v.status() for k, v in _DETECTORS.items()},
        "pose": {k: {"available": (v.available if k != "OFF" else True), "reason": getattr(v, "reason", "ok")} for k, v in _POSES.items()},
        "current_detection": _CURRENT_DET,
        "current_pose": _CURRENT_POSE,
    }
