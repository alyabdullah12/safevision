"""
utils/classifier.py — Optional image classification stage for SafeVision Monitor.

Loads a YOLO-cls (or compatible) model and classifies a crop or full frame.
Harmful-class predictions only raise *potential* alerts above a confidence
threshold and after optional temporal stability. Always requires human review.
"""
from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

_log = logging.getLogger("aivision.classifier")

HARMFUL_CLASSES = {
    "handgun", "rifle", "shotgun", "knife", "machete", "axe",
    "scissors", "baseball_bat", "metal_rod",
}


class ObjectClassifier:
    """Thin wrapper around Ultralytics YOLO classification model."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 224,
        conf_threshold: float = 0.70,
        stable_frames: int = 3,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.stable_frames = max(1, stable_frames)
        self.device = device
        self._model = None
        self._history: Deque[Tuple[str, float]] = deque(maxlen=self.stable_frames)
        self._last_alert_ts = 0.0
        self.cooldown_sec = 2.0

    @property
    def available(self) -> bool:
        return bool(self.model_path) and os.path.isfile(self.model_path)

    def load(self) -> bool:
        if not self.available:
            return False
        if self._model is not None:
            return True
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_path)
            _log.info("Classifier loaded: %s", self.model_path)
            return True
        except Exception as e:
            _log.warning("Classifier load failed: %s", e)
            self._model = None
            return False

    def predict(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Classify a BGR image (full frame or crop).
        Returns dict: class, confidence, top3, is_harmful, alert_candidate
        """
        empty = {
            "class": "other_object",
            "confidence": 0.0,
            "top3": [],
            "is_harmful": False,
            "alert_candidate": False,
        }
        if image_bgr is None or image_bgr.size == 0:
            return empty
        if self._model is None and not self.load():
            return empty
        try:
            # Ultralytics accepts BGR numpy
            r = self._model.predict(image_bgr, imgsz=self.imgsz, verbose=False)[0]
            if r.probs is None:
                return empty
            top1 = int(r.probs.top1)
            conf = float(r.probs.top1conf)
            name = r.names.get(top1, str(top1))
            top5_ids = list(r.probs.top5)[:3]
            top5_conf = r.probs.top5conf.tolist()[:3] if hasattr(r.probs.top5conf, "tolist") else list(r.probs.top5conf)[:3]
            top3 = [
                {"class": r.names.get(int(i), str(i)), "confidence": round(float(c), 4)}
                for i, c in zip(top5_ids, top5_conf)
            ]
            is_harmful = name in HARMFUL_CLASSES
            self._history.append((name, conf))
            stable = False
            if is_harmful and conf >= self.conf_threshold and len(self._history) >= self.stable_frames:
                stable = all(
                    h[0] == name and h[1] >= self.conf_threshold * 0.9
                    for h in self._history
                )
            now = time.time()
            alert = False
            if stable and (now - self._last_alert_ts) >= self.cooldown_sec:
                alert = True
                self._last_alert_ts = now
            return {
                "class": name,
                "confidence": round(conf, 4),
                "top3": top3,
                "is_harmful": is_harmful,
                "alert_candidate": alert,
            }
        except Exception as e:
            _log.warning("Classifier predict failed: %s", e)
            return empty

    def reset_history(self) -> None:
        self._history.clear()


def load_classifier_from_config(cfg_module) -> Optional[ObjectClassifier]:
    """Factory using project config attributes."""
    path = getattr(cfg_module, "CLASSIFIER_MODEL_PATH", "") or ""
    path = path.strip()
    if not path:
        return None
    if not os.path.isabs(path):
        root = getattr(cfg_module, "PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(root, path)
    if not os.path.isfile(path):
        return None
    return ObjectClassifier(
        model_path=path,
        imgsz=int(getattr(cfg_module, "CLASSIFIER_IMGSZ", 224) or 224),
        conf_threshold=float(getattr(cfg_module, "CLASSIFIER_CONF_THRESHOLD", 0.70) or 0.70),
        stable_frames=int(getattr(cfg_module, "CLASSIFIER_STABLE_FRAMES", 3) or 3),
    )
