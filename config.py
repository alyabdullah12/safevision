"""
config.py — Central configuration for the Shoplifting / Suspicious Activity Detection System.

All tunable parameters live here. Do NOT scatter magic numbers through the codebase.

IMPORTANT — LIVE CONFIGURATION
-------------------------------
The module-level constants below are the *startup defaults*. At runtime,
everything that should be changeable from the Configuration page (shelf ROI,
thresholds, cooldowns, etc.) lives on the `CFG` singleton instead, and is
read fresh on every use rather than imported once. Any code that needs a
value to be changeable while the app is running must read it via
`config.CFG.<NAME>` (call-time lookup), not `from config import <NAME>`
(import-time snapshot). `main.py` (desktop mode, no web config page) may
still use either — `CFG` starts out equal to the defaults below.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Project root — absolute paths independent of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(PROJECT_ROOT, "config.json")

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_ID = 0           # Webcam index (try 1 if 0 fails)
FRAME_WIDTH = 640      # Desired capture width  (standard 4:3)
FRAME_HEIGHT = 480     # Desired capture height (standard 4:3)

# ---------------------------------------------------------------------------
# YOLO Models
# ---------------------------------------------------------------------------
POSE_MODEL = "yolo11n-pose.pt"      # Nano pose model — fast on CPU
DETECTION_MODEL = "yolo11n.pt"      # Nano detection model — fast on CPU
PRODUCT_MODEL_PATH = ""             # Optional custom retail-trained model.
                                     # If empty or missing, falls back to
                                     # DETECTION_MODEL (generic COCO).

# Intel OpenVINO CPU Acceleration
OPENVINO_ENABLED = True             # Enable Intel OpenVINO CPU acceleration
OPENVINO_DEVICE = "intel:cpu"       # Target Intel CPU directly (never force HD 620)
OPENVINO_DET_MODEL = "yolo11n_openvino_model"
OPENVINO_POSE_MODEL = "yolo11n-pose_openvino_model"

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.25          # Minimum detection confidence (0-1)
IOU_THRESHOLD = 0.45                # Non-max suppression IoU threshold
IMGSZ = 320                         # YOLO input size (320/384/416). 320 gives fastest CPU inference.
MAX_DET = 20                        # Cap detections per frame (speed)
# Object detector can run less often than the pose model — big FPS win on CPU.
DETECTION_EVERY_N_FRAMES = 2        # object model every N processed frames
EMOTION_EVERY_N_FRAMES = 3          # emotion CNN every N processed frames per person (cached in between)
MAX_FACES_PER_FRAME = 6             # cap emotion CNN face evaluations per frame on CPU
MIN_FACE_SIZE_PX = 28               # minimum face crop size (px) before reporting FACE_TOO_SMALL
ENABLE_OBJECT_DETECTION = True     # ON for security object / harmful-item checks
SECURITY_MODE = True               # Watch for knife/bat/scissors + optional gun model
HARMFUL_CONFIDENCE = 0.50          # Min conf to raise harmful-object alert (0.50 prevents false clutter alarms)
WEAPON_MODEL_PATH = "weapon_model.pt"  # Optional gun model file in project folder
SECURITY_SCAN_EVERY = 1               # Run weapon/harmful scan every N processed frames
SECURITY_MULTI_SCALE = False          # Single-scale on CPU to prevent frame drops
HARMFUL_ALERT_COOLDOWN = 1.5          # Seconds between repeated harmful alarms
PERFORMANCE_PRESET = "fast"   # fast | balanced | accurate
FRAME_SPEED_MODE = "realtime"         # "realtime" (unthrottled) | "slow" (~6 FPS) | "full_slow" (~2.5 FPS)
FRAME_DELAY_SEC = 0.0                 # Frame pacing delay (seconds) in realtime mode
FRAME_FIT_MODE = "contain"            # "contain" (aspect ratio fit) | "cover" (full frame fill)
NIGHT_MODE = False                # Disabled — live view is always normal color camera
NIGHT_MODE_ENHANCE = True         # Adaptive CLAHE + Gamma on inference frame in dim conditions
MULTI_ZONE_ENABLED = False        # Enable multiple monitored shelves / areas
FACE_ATTRIBUTES = False          # Optional HF emotion estimates (needs HF_API_TOKEN)
FACE_GENDER = False              # Optional HF gender estimate (off by default)
ZONES = [
    {"id": 1, "name": "Shelf 1", "roi": [100, 100, 600, 450], "type": "shelf", "color": [0, 215, 255]},
]

# ---------------------------------------------------------------------------
# Shelf / Product Region of Interest (ROI) — pixels & normalized [0..1]
# ---------------------------------------------------------------------------
SHELF_X1 = 100
SHELF_Y1 = 100
SHELF_X2 = 600
SHELF_Y2 = 450
SHELF_ROI_NORM = [0.15625, 0.208333, 0.9375, 0.9375]  # Normalized [x1/W, y1/H, x2/W, y2/H]
CAMERA_ROIS: Dict[str, List[int]] = {
    "0": [100, 100, 600, 450],
}
CAMERAS_CONFIG: List[Dict[str, Any]] = [
    {
        "id": 0,
        "name": "Primary Full-Scene Camera",
        "role": "unified",
        "width": 640,
        "height": 480,
        "enabled": True,
        "roi_norm": [0.15625, 0.208333, 0.9375, 0.9375],
    }
]

# Proximity threshold: how close (px) a wrist must be to the shelf to count
HAND_SHELF_PROXIMITY_PX = 80        # pixels

# Proximity threshold: how close (px) a wrist must be to an object's bbox
# for that object to be considered "held" / "interacted with" by that hand.
HAND_OBJECT_PROXIMITY_PX = 70       # pixels

# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------
TRACKING_STALENESS_SECONDS = 5.0    # Remove a person if unseen for this long

# YOLO tracker used for person re-identification across frames. ByteTrack is
# explicit (not left to the ultralytics default) so tracking behaviour is
# predictable; it's also lighter than BoT-SORT, which matters on CPU.
# When the tracker temporarily fails to assign an id to a detection (no
# box.id that frame), TrackIDResolver (utils/tracking.py) recovers the same
# stable id via IoU/centroid matching instead of minting a throwaway one —
# see TRACK_ID_TTL_FRAMES below.
TRACKER_CONFIG = "bytetrack.yaml"

# How many consecutive processed frames a stable person ID is kept "alive"
# for short-term re-identification after the tracker stops reporting it
# (occlusion, brief misdetection, tracker id churn). Recovery uses IoU
# first, falling back to centroid distance, against every ID still within
# this window — see utils/tracking.py:TrackIDResolver.
TRACK_ID_TTL_FRAMES = 20

# ---------------------------------------------------------------------------
# Temporal Analysis
# ---------------------------------------------------------------------------
HISTORY_LENGTH = 30                 # Number of frames kept per person

# Movement analysis thresholds (pixels / second) — real frame history based
MOVE_STATIONARY_PX_S = 15.0
MOVE_SLOW_PX_S = 60.0
MOVE_NORMAL_PX_S = 150.0
MOVE_FAST_PX_S = 280.0
MOVE_SUDDEN_PX_S = 400.0
PX_PER_METER_APPROX = 80.0          # rough calibration for approximate m/s

# Minimum CONSECUTIVE frames a signal must persist before it counts as
# sustained interaction. This is a streak counter, not a lifetime counter -
# it resets after INTERACTION_RESET_FRAMES consecutive "away" frames.
INTERACTION_MIN_FRAMES = 5
SUSPICIOUS_MIN_FRAMES = 10

# How many consecutive frames with NO shelf/hand/object signal are required
# before an interaction streak is considered over and resets to zero.
# A small buffer (rather than 1) absorbs single-frame pose/tracking noise.
INTERACTION_RESET_FRAMES = 8

# How many consecutive frames a person must be away from the shelf (after
# having interacted) before "moved away" is cleared, if they never left
# with an object in hand.
DISENGAGE_RESET_FRAMES = 15

# ---------------------------------------------------------------------------
# Suspicion Score Thresholds
# ---------------------------------------------------------------------------
SUSPICION_THRESHOLD = 0.70          # Score >= this -> POTENTIALLY SUSPICIOUS

# Score component weights (must sum to <= 1.0)
SCORE_NEAR_SHELF = 0.10
SCORE_HAND_NEAR_SHELF = 0.15
SCORE_SUSTAINED_INTERACTION = 0.15
SCORE_OBJECT_INTERACTION = 0.20
SCORE_MOVEMENT_AWAY = 0.20          # generic "walked off after interacting", no confirmed item
SCORE_CONFIRMED_REMOVAL = 0.55      # strong signal: item tracked leaving the shelf region
                                     # in-hand AND the person moving away with it
SCORE_REPEATED_PATTERN = 0.20

# Score decay: how much the score is allowed to fall per frame when the
# underlying signals are no longer present. Prevents both permanent
# "stickiness" (old bug) and single-frame flicker (no decay would cause).
SCORE_DECAY_PER_FRAME = 0.015

# When a person visibly returns a held object to the shelf ROI, the score
# is pulled toward this multiplier of its current value (strong, fast
# de-escalation - a returned item is meaningful negative evidence).
PUTBACK_SCORE_MULTIPLIER = 0.35

# ---------------------------------------------------------------------------
# Alert / Cooldown
# ---------------------------------------------------------------------------
ALERT_COOLDOWN = 10                 # Minimum seconds between alerts per person

# ---------------------------------------------------------------------------
# Evidence / logs / recordings — always relative to PROJECT_ROOT
# ---------------------------------------------------------------------------
EVIDENCE_DIR = os.path.join(PROJECT_ROOT, "evidence")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
RECORDINGS_DIR = os.path.join(PROJECT_ROOT, "recordings")
UPLOADS_DIR = os.path.join(PROJECT_ROOT, "uploads")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CSV_PATH = os.path.join(LOGS_DIR, "events.csv")
FEEDBACK_PATH = os.path.join(LOGS_DIR, "feedback.json")
APP_LOG_PATH = os.path.join(LOGS_DIR, "app.log")

# Short video clip recorded automatically starting the instant an alert
# fires (screenshots only capture one frame; a clip shows what actually
# happened, which is far more useful for the human reviewer).
RECORD_ALERT_CLIPS = True
ALERT_CLIP_SECONDS = 5.0            # How many seconds to record after an alert
ALERT_CLIP_FPS = 10.0               # Playback FPS baked into the saved clip

# ---------------------------------------------------------------------------
# Debug / Display
# ---------------------------------------------------------------------------
DEBUG = True                        # Show per-person debug overlay

SHOW_SKELETON = True                # Draw pose skeleton
SHOW_KEYPOINTS = True               # Draw keypoint dots
SHOW_BBOXES = True                  # Draw person bounding boxes
SHOW_OBJECTS = True                 # Draw YOLO object detections

# When True, the camera feed itself stays completely clean — no boxes,
# labels, IDs, FPS text, or alert banners drawn on top of the video.
# All of that detail still gets computed exactly as before and is sent
# to the dashboard's side panels (AI Detection Info, Detected Objects,
# Subjects, the top Danger banner) via the normal state_update /
# harmful_alert socket events — it just doesn't clutter the picture.
CLEAN_CAMERA_FEED = False

# Optional Windows beep on alert (does nothing on non-Windows)
ALERT_BEEP = True
ALERT_BEEP_FREQ = 1000              # Hz
ALERT_BEEP_DURATION = 500           # ms

# ---------------------------------------------------------------------------
# Frame processing
# ---------------------------------------------------------------------------
PROCESS_EVERY_N_FRAMES = 1          # Set >1 to skip frames for performance
                                    # (1 = process every frame)


# ---------------------------------------------------------------------------
# Live runtime configuration singleton
# ---------------------------------------------------------------------------
# Fields the Configuration page (or any other caller) is allowed to change
# while the app is running, with the type each value must be cast to and an
# optional (min, max) clamp so a bad value from the UI can never crash
# detection or produce an unusable state.
_LIVE_FIELDS: Dict[str, tuple] = {
    "CAMERA_ID":                 (str,   None),
    "FRAME_WIDTH":                (int,   (160, 3840)),
    "FRAME_HEIGHT":               (int,   (120, 2160)),
    "CONFIDENCE_THRESHOLD":       (float, (0.05, 0.95)),
    "IOU_THRESHOLD":              (float, (0.05, 0.95)),
    "SHELF_X1":                   (int,   (0, 10000)),
    "SHELF_Y1":                   (int,   (0, 10000)),
    "SHELF_X2":                   (int,   (0, 10000)),
    "SHELF_Y2":                   (int,   (0, 10000)),
    "HAND_SHELF_PROXIMITY_PX":    (int,   (5, 1000)),
    "HAND_OBJECT_PROXIMITY_PX":   (int,   (5, 1000)),
    "TRACKING_STALENESS_SECONDS": (float, (0.5, 60.0)),
    "TRACKER_CONFIG":             (str,   None),
    "TRACK_ID_TTL_FRAMES":        (int,   (1, 300)),
    "HISTORY_LENGTH":             (int,   (5, 300)),
    "INTERACTION_MIN_FRAMES":     (int,   (1, 300)),
    "SUSPICIOUS_MIN_FRAMES":      (int,   (1, 300)),
    "INTERACTION_RESET_FRAMES":   (int,   (1, 300)),
    "DISENGAGE_RESET_FRAMES":     (int,   (1, 300)),
    "SUSPICION_THRESHOLD":        (float, (0.1, 1.0)),
    "SCORE_CONFIRMED_REMOVAL":    (float, (0.0, 1.0)),
    "SCORE_DECAY_PER_FRAME":      (float, (0.0, 0.5)),
    "PUTBACK_SCORE_MULTIPLIER":   (float, (0.0, 1.0)),
    "ALERT_COOLDOWN":             (float, (0.0, 3600.0)),
    "PROCESS_EVERY_N_FRAMES":     (int,   (1, 30)),
    "DETECTION_EVERY_N_FRAMES":   (int,   (1, 30)),
    "EMOTION_EVERY_N_FRAMES":     (int,   (1, 15)),
    "MAX_FACES_PER_FRAME":        (int,   (1, 20)),
    "MIN_FACE_SIZE_PX":           (int,   (16, 128)),
    "ENABLE_OBJECT_DETECTION":    (bool,  None),
    "SECURITY_MODE":              (bool,  None),
    "HARMFUL_CONFIDENCE":         (float, (0.35, 0.95)),
    "SECURITY_SCAN_EVERY":        (int,   (1, 10)),
    "SECURITY_MULTI_SCALE":       (bool,  None),
    "HARMFUL_ALERT_COOLDOWN":     (float, (0.5, 60.0)),
    "IMGSZ":                      (int,   (160, 1280)),
    "MAX_DET":                    (int,   (5, 300)),
    "PERFORMANCE_PRESET":         (str,   None),
    "NIGHT_MODE":                 (bool,  None),
    "NIGHT_MODE_ENHANCE":         (bool,  None),
    "MULTI_ZONE_ENABLED":         (bool,  None),
    "FACE_ATTRIBUTES":            (bool,  None),
    "FACE_GENDER":                (bool,  None),
    "DEBUG":                      (bool,  None),
    "CLEAN_CAMERA_FEED":          (bool,  None),
    "RECORD_ALERT_CLIPS":         (bool,  None),
    "ALERT_CLIP_SECONDS":         (float, (1.0, 30.0)),
    "FRAME_SPEED_MODE":           (str,   None),
    "FRAME_DELAY_SEC":            (float, (0.0, 5.0)),
    "FRAME_FIT_MODE":             (str,   None),
    "OPENVINO_ENABLED":           (bool,  None),
    "OPENVINO_DEVICE":            (str,   None),
}


class RuntimeConfig:
    """
    Thread-safe, mutable configuration that mirrors the module-level
    defaults above and automatically persists changes to config.json.
    Survives system reboots and power outages.
    """

    def __init__(self) -> None:
        object.__setattr__(self, "_lock", threading.RLock())
        init_vals = {name: globals()[name] for name in _LIVE_FIELDS}
        init_vals["ZONES"] = [
            {
                "id": 1,
                "name": "Shelf 1",
                "roi": [init_vals["SHELF_X1"], init_vals["SHELF_Y1"], init_vals["SHELF_X2"], init_vals["SHELF_Y2"]],
                "type": "shelf",
                "color": [0, 215, 255]
            }
        ]
        init_vals["SHELF_ROI_NORM"] = list(SHELF_ROI_NORM)
        init_vals["CAMERA_ROIS"] = dict(CAMERA_ROIS)
        init_vals["CAMERAS_CONFIG"] = list(CAMERAS_CONFIG)
        object.__setattr__(self, "_values", init_vals)
        self.load_from_disk()

    def _sync_normalized_roi(self) -> None:
        """Recompute normalized [0..1] shelf coordinates and per-camera ROI from current pixel ROI."""
        fw = max(1, int(self._values.get("FRAME_WIDTH", 640)))
        fh = max(1, int(self._values.get("FRAME_HEIGHT", 480)))
        x1 = max(0, min(fw - 10, int(self._values.get("SHELF_X1", 100))))
        y1 = max(0, min(fh - 10, int(self._values.get("SHELF_Y1", 100))))
        x2 = max(x1 + 10, min(fw, int(self._values.get("SHELF_X2", 600))))
        y2 = max(y1 + 10, min(fh, int(self._values.get("SHELF_Y2", 450))))
        self._values["SHELF_ROI_NORM"] = [
            round(x1 / fw, 6),
            round(y1 / fh, 6),
            round(x2 / fw, 6),
            round(y2 / fh, 6),
        ]
        cam_key = str(self._values.get("CAMERA_ID", 0))
        if not isinstance(self._values.get("CAMERA_ROIS"), dict):
            self._values["CAMERA_ROIS"] = {}
        self._values["CAMERA_ROIS"][cam_key] = [x1, y1, x2, y2]

    def get_scaled_shelf_roi(
        self,
        frame_w: Optional[int] = None,
        frame_h: Optional[int] = None,
        camera_id: Any = None,
    ) -> tuple:
        """
        Return resolution-scaled, bounds-clamped (x1, y1, x2, y2) shelf ROI for `(frame_w, frame_h)`.
        Preserves the exact relative shelf zone even if camera capture resolution changes.
        """
        with self._lock:
            cfg_w = max(1, int(self._values.get("FRAME_WIDTH", 640)))
            cfg_h = max(1, int(self._values.get("FRAME_HEIGHT", 480)))
            target_w = max(64, int(frame_w)) if frame_w else cfg_w
            target_h = max(64, int(frame_h)) if frame_h else cfg_h

            raw_x1 = int(self._values.get("SHELF_X1", 100))
            raw_y1 = int(self._values.get("SHELF_Y1", 100))
            raw_x2 = int(self._values.get("SHELF_X2", 600))
            raw_y2 = int(self._values.get("SHELF_Y2", 450))

            if camera_id is not None:
                cam_rois = self._values.get("CAMERA_ROIS") or {}
                cam_box = cam_rois.get(str(camera_id))
                if isinstance(cam_box, (list, tuple)) and len(cam_box) == 4:
                    raw_x1, raw_y1, raw_x2, raw_y2 = (int(v) for v in cam_box)

            if target_w == cfg_w and target_h == cfg_h:
                sx1, sy1, sx2, sy2 = raw_x1, raw_y1, raw_x2, raw_y2
            else:
                scale_x = target_w / float(cfg_w)
                scale_y = target_h / float(cfg_h)
                sx1 = int(round(raw_x1 * scale_x))
                sy1 = int(round(raw_y1 * scale_y))
                sx2 = int(round(raw_x2 * scale_x))
                sy2 = int(round(raw_y2 * scale_y))

            if sx1 > sx2:
                sx1, sx2 = sx2, sx1
            if sy1 > sy2:
                sy1, sy2 = sy2, sy1

            sx1 = max(0, min(target_w - 20, sx1))
            sy1 = max(0, min(target_h - 20, sy1))
            sx2 = max(sx1 + 20, min(target_w, sx2))
            sy2 = max(sy1 + 20, min(target_h, sy2))
            return (sx1, sy1, sx2, sy2)

    def load_from_disk(self) -> bool:
        """Loads configuration from config.json if it exists."""
        if not os.path.isfile(CONFIG_FILE):
            return False
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                with self._lock:
                    for name, val in data.items():
                        if name in _LIVE_FIELDS:
                            cast, bounds = _LIVE_FIELDS[name]
                            try:
                                if cast is bool:
                                    cval = bool(val)
                                elif name == "CAMERA_ID":
                                    sval = str(val).strip()
                                    cval = int(sval) if sval.lstrip("-").isdigit() else sval
                                else:
                                    cval = cast(val)
                                    if bounds is not None:
                                        cval = max(bounds[0], min(bounds[1], cval))
                                self._values[name] = cval
                            except Exception:
                                pass
                        elif name == "ZONES" and isinstance(val, list):
                            self._values["ZONES"] = val
                        elif name == "CAMERA_ROIS" and isinstance(val, dict):
                            self._values["CAMERA_ROIS"] = val
                        elif name == "CAMERAS_CONFIG" and isinstance(val, list):
                            self._values["CAMERAS_CONFIG"] = val
                    self._sync_normalized_roi()
                return True
        except Exception as e:
            print(f"[CONFIG] Error loading {CONFIG_FILE}: {e}")
        return False

    def save_to_disk(self) -> bool:
        """Atomically saves live configuration to config.json."""
        try:
            tmp_file = CONFIG_FILE + ".tmp"
            with self._lock:
                to_save = dict(self._values)
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(to_save, f, indent=2)
            os.replace(tmp_file, CONFIG_FILE)
            return True
        except Exception as e:
            print(f"[CONFIG] Error saving {CONFIG_FILE}: {e}")
            return False

    def __getattr__(self, name: str) -> Any:
        values = object.__getattribute__(self, "_values")
        if name in values:
            with object.__getattribute__(self, "_lock"):
                return values[name]
        if name in globals():
            return globals()[name]
        raise AttributeError(name)

    def get(self, name: str, default: Any = None) -> Any:
        with self._lock:
            return self._values.get(name, default)

    def update(self, data: Dict[str, Any]) -> Dict[str, str]:
        """
        Validate + apply a dict of {NAME: value}. Invalid entries are
        skipped (never raise, never crash the app) and reported back.
        Automatically persists to disk.
        """
        errors: Dict[str, str] = {}
        with self._lock:
            if "ZONES" in data and isinstance(data["ZONES"], list):
                self._values["ZONES"] = data["ZONES"]
                if len(self._values["ZONES"]) > 0:
                    z1_roi = self._values["ZONES"][0].get("roi")
                    if z1_roi and len(z1_roi) == 4:
                        self._values["SHELF_X1"] = int(z1_roi[0])
                        self._values["SHELF_Y1"] = int(z1_roi[1])
                        self._values["SHELF_X2"] = int(z1_roi[2])
                        self._values["SHELF_Y2"] = int(z1_roi[3])

            if "SHELF_ROI_NORM" in data and isinstance(data["SHELF_ROI_NORM"], (list, tuple)) and len(data["SHELF_ROI_NORM"]) == 4:
                try:
                    nx1, ny1, nx2, ny2 = (max(0.0, min(1.0, float(v))) for v in data["SHELF_ROI_NORM"])
                    fw = max(1, int(self._values.get("FRAME_WIDTH", 640)))
                    fh = max(1, int(self._values.get("FRAME_HEIGHT", 480)))
                    self._values["SHELF_X1"] = int(round(nx1 * fw))
                    self._values["SHELF_Y1"] = int(round(ny1 * fh))
                    self._values["SHELF_X2"] = int(round(nx2 * fw))
                    self._values["SHELF_Y2"] = int(round(ny2 * fh))
                except Exception:
                    errors["SHELF_ROI_NORM"] = "invalid normalized ROI coordinates"

            if "CAMERA_ROIS" in data and isinstance(data["CAMERA_ROIS"], dict):
                self._values["CAMERA_ROIS"].update(data["CAMERA_ROIS"])

            if "CAMERAS_CONFIG" in data and isinstance(data["CAMERAS_CONFIG"], list):
                self._values["CAMERAS_CONFIG"] = data["CAMERAS_CONFIG"]

            for name, raw in data.items():
                if name not in _LIVE_FIELDS:
                    continue
                cast, bounds = _LIVE_FIELDS[name]
                try:
                    if cast is bool:
                        val = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("1", "true", "yes", "on")
                    elif name == "CAMERA_ID":
                        sval = str(raw).strip()
                        val = int(sval) if sval.lstrip("-").isdigit() else sval
                    else:
                        val = cast(raw)
                        if bounds is not None:
                            lo, hi = bounds
                            val = max(lo, min(hi, val))
                except (ValueError, TypeError):
                    errors[name] = f"invalid value for {name}: {raw!r}"
                    continue
                self._values[name] = val

            # Keep the shelf rectangle sane and enforce minimum 20x20 size
            if self._values["SHELF_X1"] > self._values["SHELF_X2"]:
                self._values["SHELF_X1"], self._values["SHELF_X2"] = (
                    self._values["SHELF_X2"], self._values["SHELF_X1"],
                )
            if self._values["SHELF_Y1"] > self._values["SHELF_Y2"]:
                self._values["SHELF_Y1"], self._values["SHELF_Y2"] = (
                    self._values["SHELF_Y2"], self._values["SHELF_Y1"],
                )
            if self._values["SHELF_X2"] - self._values["SHELF_X1"] < 20:
                self._values["SHELF_X2"] = self._values["SHELF_X1"] + 20
            if self._values["SHELF_Y2"] - self._values["SHELF_Y1"] < 20:
                self._values["SHELF_Y2"] = self._values["SHELF_Y1"] + 20

            self._sync_normalized_roi()

            # Sync primary shelf ROI to Zone 1
            if "ZONES" in self._values and len(self._values["ZONES"]) > 0:
                self._values["ZONES"][0]["roi"] = [
                    self._values["SHELF_X1"],
                    self._values["SHELF_Y1"],
                    self._values["SHELF_X2"],
                    self._values["SHELF_Y2"],
                ]

        self.save_to_disk()
        return errors

    def as_dict(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._values)



# Performance presets — applied via CFG.apply_performance_preset(name)
PERFORMANCE_PRESETS = {
    # Fast: Pose + fast object detection on CPU (~16 FPS)
    "fast": {
        "IMGSZ": 320,
        "PROCESS_EVERY_N_FRAMES": 1,
        "DETECTION_EVERY_N_FRAMES": 2,
        "ENABLE_OBJECT_DETECTION": True,
        "FRAME_WIDTH": 640,
        "FRAME_HEIGHT": 480,
        "MAX_DET": 20,
        "CONFIDENCE_THRESHOLD": 0.28,
    },
    # Pose + occasional objects
    "balanced": {
        "IMGSZ": 320,
        "PROCESS_EVERY_N_FRAMES": 1,
        "DETECTION_EVERY_N_FRAMES": 4,
        "ENABLE_OBJECT_DETECTION": True,
        "FRAME_WIDTH": 640,
        "FRAME_HEIGHT": 480,
        "MAX_DET": 20,
        "CONFIDENCE_THRESHOLD": 0.30,
    },
    "accurate": {
        "IMGSZ": 416,
        "PROCESS_EVERY_N_FRAMES": 1,
        "DETECTION_EVERY_N_FRAMES": 1,
        "ENABLE_OBJECT_DETECTION": True,
        "FRAME_WIDTH": 960,
        "FRAME_HEIGHT": 540,
        "MAX_DET": 30,
        "CONFIDENCE_THRESHOLD": 0.28,
    },
}



# ---------------------------------------------------------------------------
# Optional object classifier (YOLO-cls) — secondary stage after detection
# ---------------------------------------------------------------------------
# Place trained weights at models/classifier_best.pt after running
# classification/train_classifier.py. Leave empty to disable.
CLASSIFIER_MODEL_PATH = "models/classifier_best.pt"          # e.g. "models/classifier_best.pt"
CLASSIFIER_IMGSZ = 224
CLASSIFIER_CONF_THRESHOLD = 0.70    # Min conf for potential harmful alert
CLASSIFIER_STABLE_FRAMES = 3        # Require N consecutive high-conf frames
CLASSIFIER_ENABLED = False         # Disabled to prevent full-frame false handgun alerts

CFG = RuntimeConfig()

def apply_performance_preset(name: str) -> dict:
    """Apply a named preset onto CFG. Returns the dict applied (or {})."""
    key = (name or "").strip().lower()
    preset = PERFORMANCE_PRESETS.get(key)
    if not preset:
        return {}
    data = dict(preset)
    data["PERFORMANCE_PRESET"] = key
    CFG.update(data)
    return preset

# Default to Fast preset only on initial setup if config.json does not exist yet
if not os.path.isfile(CONFIG_FILE):
    try:
        apply_performance_preset(str(PERFORMANCE_PRESET or 'fast'))
    except Exception:
        pass
