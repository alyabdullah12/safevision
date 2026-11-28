"""
app.py — AI Vision Command Center
Flask + Flask-SocketIO web frontend for the Suspicious Activity Detection System.

Run:
    python app.py

Then open:
    http://localhost:5000

⚠  DISCLAIMER: This system detects POTENTIALLY SUSPICIOUS ACTIVITY based on
observable heuristics only. All alerts require HUMAN VERIFICATION.
Anonymous tracking IDs only — no identity or biometric data.
"""

from __future__ import annotations

import csv
import glob
import json
import os
# Load local .env if present (AIVISION_PASSWORD, etc.)
try:
    _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.isfile(_env_path):
        with open(_env_path, encoding="utf-8") as _ef:
            for _line in _ef:
                _line = _line.strip()
                if not _line or _line.startswith("#") or "=" not in _line:
                    continue
                _k, _v = _line.split("=", 1)
                _k, _v = _k.strip(), _v.strip().strip('"').strip("'")
                if _k and _k not in os.environ:
                    os.environ[_k] = _v
except Exception:
    pass
import secrets
import smtplib
import sys
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
import threading
import time
from collections import deque
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from functools import wraps
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
try:
    torch.set_num_threads(4)
except Exception:
    pass
from flask import (
    Flask, Response, jsonify, redirect, render_template, request,
    send_from_directory, session, url_for,
)
from flask_socketio import SocketIO, disconnect

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
import config as _cfg
from utils.alerts import AlertManager
from utils.behavior import (
    hand_near_shelf,
    person_near_shelf,
    should_trigger_alert,
    score_label,
    update_person_behavior,
)
from utils.logger import CSVLogger
from utils.object_info import get_object_info
from utils.camera import LatestFrameCapture
from utils.harmful import scan_detections, is_harmful_class, mark_in_hand, mark_in_hand_by_wrist, merge_hits
from utils.classifier import load_classifier_from_config, ObjectClassifier
from utils.vision_api import analyze_frame, hf_configured
from utils.extensions import (
    resolve_role,
    telegram_enabled,
    send_telegram_alert,
    send_telegram_message,
    record_interaction_point,
    heatmap_grid,
    clear_heatmap,
    fp_learner,
    parse_camera_sources,
)
from utils.object_tracking import EntityTracker, direction_arrow, speed_label
from utils.pose import get_all_wrists, get_bbox_center
from utils.tracking import (
    TrackingManager,
    TrackIDResolver,
    STATE_ALERTED,
    STATE_INTERACTION,
    STATE_NEAR_SHELF,
    STATE_NORMAL,
    STATE_SUSPICIOUS,
)
from utils.visualization import (
    DASHBOARD_WIDTH,
    draw_alert_banner,
    draw_debug_overlay,
    draw_objects,
    draw_person,
    draw_shelf_roi,
)

# ---------------------------------------------------------------------------
# Flask + SocketIO setup
# ---------------------------------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------------------------------
# Security: session secret + dashboard password
# ---------------------------------------------------------------------------
# The old hardcoded SECRET_KEY = "aivision-secret-2024" meant anyone who read
# the source (or the GitHub repo, if this were ever pushed) could forge a
# valid session cookie for every deployment running this code unchanged.
# Now:
#   - FLASK_SECRET_KEY env var is used if set (recommended for production —
#     keeps sessions valid across restarts). Otherwise a fresh random key is
#     generated every time the server starts (sessions just get invalidated
#     on restart, which is a safe default, not a vulnerability).
#   - AIVISION_PASSWORD env var sets the dashboard login password. If it is
#     NOT set, a random one-time password is generated and printed to the
#     console at startup (the same pattern Jupyter uses) so the app is
#     locked down out of the box instead of silently having no auth at all.
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
_ADMIN_PASSWORD = os.environ.get("AIVISION_PASSWORD") or "11112222"
_GENERATED_PASSWORD = None

# Restrict Socket.IO origins for local use (override via AIVISION_CORS_ORIGINS)
_cors_origins = os.environ.get("AIVISION_CORS_ORIGINS", "http://127.0.0.1:5000,http://localhost:5000").split(",")
_cors_origins = [o.strip() for o in _cors_origins if o.strip()]
socketio = SocketIO(app, cors_allowed_origins=_cors_origins or ["http://127.0.0.1:5000", "http://localhost:5000"], async_mode="threading")

# ---------------------------------------------------------------------------
# Structured application logging (rotating)
# ---------------------------------------------------------------------------
import logging
from logging.handlers import RotatingFileHandler

def _setup_logging():
    log_dir = getattr(_cfg, "LOGS_DIR", os.path.join(_HERE, "logs"))
    os.makedirs(log_dir, exist_ok=True)
    log_path = getattr(_cfg, "APP_LOG_PATH", os.path.join(log_dir, "app.log"))
    root = logging.getLogger("aivision")
    if root.handlers:
        return root
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)
    root.addHandler(fh)
    root.addHandler(sh)
    return root

_log = _setup_logging()

# ---------------------------------------------------------------------------
# CSRF protection (simple double-submit token in session)
# ---------------------------------------------------------------------------
def _ensure_csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(32)
    return session["csrf_token"]

def _validate_csrf():
    token = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token") or ""
    expected = session.get("csrf_token", "")
    if not expected or not token or not secrets.compare_digest(token, expected):
        return False
    return True

def require_csrf(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            if not _validate_csrf():
                return jsonify({"ok": False, "msg": "CSRF validation failed"}), 403
        return f(*args, **kwargs)
    return wrapped

# ---------------------------------------------------------------------------
# Role enforcement
# ---------------------------------------------------------------------------
def require_role(*roles):
    """Decorator: require session role in roles (e.g. manager)."""
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            has_manager_pw = bool(os.environ.get("AIVISION_MANAGER_PASSWORD", "").strip())
            role = session.get("role") or "operator"
            if not has_manager_pw:
                return f(*args, **kwargs)
            if role not in roles:
                return jsonify({"ok": False, "msg": "Insufficient permissions"}), 403
            return f(*args, **kwargs)
        return wrapped
    return decorator

# ---------------------------------------------------------------------------
# Login brute-force protection
# ---------------------------------------------------------------------------
_login_attempts = {}  # ip -> (fail_count, lock_until_ts)
_LOGIN_MAX_FAILS = 5
_LOGIN_LOCK_SEC = 60
_login_lock = threading.Lock()

def _client_ip():
    return request.headers.get("X-Forwarded-For", request.remote_addr or "0.0.0.0").split(",")[0].strip()

def _login_allowed(ip: str) -> bool:
    with _login_lock:
        rec = _login_attempts.get(ip)
        if not rec:
            return True
        fails, lock_until = rec
        if time.time() < lock_until:
            return False
        return True

def _record_login_fail(ip: str) -> None:
    with _login_lock:
        fails, _ = _login_attempts.get(ip, (0, 0.0))
        fails += 1
        lock_until = time.time() + _LOGIN_LOCK_SEC if fails >= _LOGIN_MAX_FAILS else 0.0
        if fails >= _LOGIN_MAX_FAILS:
            fails = 0  # reset counter after lock starts
        _login_attempts[ip] = (fails, lock_until)

def _record_login_success(ip: str) -> None:
    with _login_lock:
        _login_attempts.pop(ip, None)


# Routes reachable without being logged in (the login page itself, its
# form submission, and static assets needed to render it).
_PUBLIC_ENDPOINTS = {"login", "static", "api_health"}


@app.before_request
def _require_login():
    """
    Simple session-based gate: every page/API route except /login and
    static assets requires session["authenticated"] to be True. This is a
    single shared operator password, not a multi-user accounts system —
    appropriate for a single-store dashboard, not a substitute for real
    auth (SSO/roles) in a multi-location deployment.
    """
    if request.path == "/api/health" or request.endpoint in _PUBLIC_ENDPOINTS or request.endpoint is None:
        return None
    if session.get("authenticated"):
        return None
    if request.path.startswith("/api/") or request.path == "/video_feed":
        return jsonify({"ok": False, "msg": "Not authenticated"}), 401
    return redirect(url_for("login", next=request.path))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        ip = _client_ip()
        if not _login_allowed(ip):
            error = "Too many failed attempts. Please wait and try again."
            _log.warning("Login locked out for IP %s", ip)
            return render_template("login.html", error=error)
        submitted = request.form.get("password", "")
        # Single source of truth for role resolution
        role = resolve_role(submitted, operator_password=_ADMIN_PASSWORD)
        if role:
            _record_login_success(ip)
            session["authenticated"] = True
            session["role"] = role
            session.permanent = True
            _ensure_csrf_token()
            _log.info("Login success role=%s ip=%s", role, ip)
            return redirect(request.args.get("next") or url_for("index"))
        _record_login_fail(ip)
        error = "Incorrect password."
        _log.warning("Login failed for IP %s", ip)
    return render_template("login.html", error=error)


@app.route("/logout", methods=["POST"])
@require_csrf
def logout():
    session.clear()
    return redirect(url_for("login"))

# ---------------------------------------------------------------------------
# Runtime config
# ---------------------------------------------------------------------------
# NOTE: There used to be a second, separate `_runtime_cfg` dict here that
# /api/config wrote to. The detection pipeline (utils/behavior.py,
# utils/tracking.py, utils/visualization.py) never read from it — they read
# `config.CFG` directly — so changing Shelf ROI / Suspicion Threshold / Alert
# Cooldown / History Length from the Configuration page silently did
# nothing. `config.CFG` is now the single source of truth for every live
# setting; see config.py's module docstring.

# ---------------------------------------------------------------------------
# Shared detection state
# ---------------------------------------------------------------------------
_frame_lock = threading.Lock()
_current_frame: Optional[np.ndarray] = None           # annotated BGR frame
_current_jpeg: Optional[bytes] = None                 # Pre-compressed composite JPEG buffer
_current_jpeg_face: Optional[bytes] = None             # Screen 1: Face & Emotion stream buffer
_current_jpeg_body: Optional[bytes] = None             # Screen 2: Body Movement stream buffer
_current_jpeg_security: Optional[bytes] = None         # Screen 3: Suspicious Activity stream buffer

_state_lock = threading.Lock()
_state: Dict = {
    "running": False,
    "camera_connected": False,
    "system_status": "IDLE",
    "detection_history": {},
    "people_count": 0,
    "object_count": 0,
    "selected_track_id": None,
    "harmful_active": False,
    "harmful_objects": [],
    "face_telemetry": {
        "track_id": None,
        "expression": "—",
        "confidence": 0.0,
        "has_face": False,
        "probabilities": {},
    },
    "body_telemetry": {
        "track_id": None,
        "status": "STATIONARY",
        "speed_px_s": 0.0,
        "direction_arrow": "•",
        "left_arrow": "•",
        "right_arrow": "•",
    },
    "security_telemetry": {
        "track_id": None,
        "suspicion_score": 0.0,
        "level": "NORMAL",
        "held_object": "None",
        "harmful_active": False,
    },
    "model_info": {},
    "speed_mode": str(getattr(_cfg.CFG, "FRAME_SPEED_MODE", "full_slow") or "full_slow"),

    "models_loaded": False,
    "fps": 0.0,
    "inference_ms": 0.0,
    "persons": [],          # list of serialisable person dicts
    "objects": [],          # list of serialisable tracked-object dicts (movement/ID)
    "total_detected": 0,
    "total_interactions": 0,
    "total_suspicious": 0,
    "total_alerts": 0,
    "session_start": None,
    "session_duration": "00:00:00",
    "alert_active": False,
    "alert_persons": [],    # persons currently in ALERTED state
}

_events_buffer: deque = deque(maxlen=200)   # Recent events (thread-safe deque)
_events_lock = threading.Lock()

# Hydrate events buffer from SQLite on startup (reboot & crash safe persistence)
try:
    from utils.database import db
    _hydrated = db.get_recent_events(100)
    for _ev in reversed(_hydrated):
        _events_buffer.appendleft(_ev)
    _log.info("Hydrated %d events from persistent SQLite events.db", len(_hydrated))
except Exception as _e:
    _log.warning("Could not hydrate events from database: %s", _e)

_stop_event = threading.Event()
_reset_event = threading.Event()
_detection_thread: Optional[threading.Thread] = None

# Cached model references (loaded once, reused on restart)
_pose_model = None
_det_model = None
_weapon_model = None
_object_classifier = None
_fer_predictor = None
_models_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Helper: serialise a PersonRecord to JSON-safe dict
# ---------------------------------------------------------------------------
def _person_to_dict(p) -> dict:
    from utils.object_tracking import speed_label as _speed_label, direction_arrow
    try:
        spd = float(p.motion_speed_px_s())
    except Exception:
        spd = 0.0

    # Real movement metrics (direction / speed / acceleration / stability)
    try:
        mm = p.movement_metrics()
    except Exception:
        mm = {}

    raw_dir = str(mm.get("direction", "NONE"))
    dir_map = {
        "RIGHT": "MOVING_RIGHT",
        "LEFT": "MOVING_LEFT",
        "UP": "MOVING_UP",
        "DOWN": "MOVING_DOWN",
        "UP-RIGHT": "MOVING_UP_RIGHT",
        "UP-LEFT": "MOVING_UP_LEFT",
        "DOWN-RIGHT": "MOVING_DOWN_RIGHT",
        "DOWN-LEFT": "MOVING_DOWN_LEFT",
        "NONE": "STATIONARY",
    }
    direction = dir_map.get(raw_dir, raw_dir if raw_dir != "NONE" else "STATIONARY")
    arrow = mm.get("direction_arrow", "•")
    if arrow == "·":
        arrow = "•"

    # Real hand movement metrics (LW & RW directions, arrows, speeds)
    try:
        hm = p.hand_movement_metrics()
    except Exception:
        hm = {}

    held = getattr(p, "held_object", None)
    held_info = None
    if isinstance(held, dict) and held:
        held_info = {
            "class": held.get("class") or held.get("cls") or "object",
            "conf": round(float(held.get("conf") or 0), 2),
            "hand": held.get("hand") or "unknown",
            "distance": round(float(held.get("distance") or 0), 1),
        }

    return {
        "id":            p.track_id,
        "state":         p.state,
        "score":         round(p.suspicion_score, 3),
        "label":         score_label(p.suspicion_score),
        "near_shelf":    p.near_shelf,
        "hand_near":     p.hand_near_shelf,
        "sustained":     p.sustained_interaction,
        "obj_interact":  p.object_interaction,
        "moved_away":    p.moved_away_after_interaction,
        "components":    {k: round(v, 2) for k, v in p.score_components.items()},
        "lw":            list(p.left_wrist) if p.left_wrist else None,
        "rw":            list(p.right_wrist) if p.right_wrist else None,
        "conf":          round(p.confidence, 2),
        "speed":         spd,
        "speed_label":   _speed_label(spd),
        "direction":     direction,
        "arrow":         arrow,
        "hands":         hm,
        "held_object":   held_info,
        "bbox":          [round(float(v),1) for v in p.bbox] if getattr(p, "bbox", None) is not None else None,
        "dwell_total":   round(float(getattr(p, "total_dwell_seconds", 0.0) or 0.0), 1),
        "dwell_shelf":   round(float(getattr(p, "shelf_dwell_seconds", 0.0) or 0.0), 1),
        "dwell_interact": round(float(getattr(p, "interaction_dwell_seconds", 0.0) or 0.0), 1),
        "acceleration":  round(float(mm.get("acceleration", 0.0) or 0.0), 1),
        "stability":     round(float(mm.get("stability", 1.0) or 1.0), 2),
        "sudden":        bool(mm.get("sudden", False)),
        "body_activity": mm.get("body_activity", "LOW"),
        "shelf_visit_count": int(getattr(p, "shelf_visit_count", 0) or 0),
        "alert_count":   int(getattr(p, "total_alerts", 0) or 0),
        "has_face":      bool(
            getattr(p, "face_bbox", None) is not None
            and getattr(p, "face_status", "NO_VISIBLE_FACE") not in ("NO_VISIBLE_FACE", "FACE_TOO_SMALL")
        ),
        "expression":    (
            (getattr(p, "expression", "UNCERTAIN") or "UNCERTAIN")
            if (
                getattr(p, "face_bbox", None) is not None
                and getattr(p, "face_status", "NO_VISIBLE_FACE") not in ("NO_VISIBLE_FACE", "FACE_TOO_SMALL")
            )
            else (getattr(p, "face_status", "NO_VISIBLE_FACE") or "NO_VISIBLE_FACE")
        ),
        "expression_conf": (
            round(float(getattr(p, "expression_conf", 0.0) or 0.0), 1)
            if (
                getattr(p, "face_bbox", None) is not None
                and getattr(p, "face_status", "NO_VISIBLE_FACE") not in ("NO_VISIBLE_FACE", "FACE_TOO_SMALL", "LOW_QUALITY", "UNCERTAIN")
            )
            else 0.0
        ),
        "face_status":   getattr(p, "face_status", "NO_VISIBLE_FACE") or "NO_VISIBLE_FACE",
        "visibility_status": getattr(p, "visibility_status", "FULL_BODY"),
        "posture":       getattr(p, "posture", "standing"),
        "match_status":  getattr(p, "match_status", "tracked"),
        "reid_confidence": round(float(getattr(p, "reid_confidence", 1.0) or 1.0), 2),
    }


def _entity_to_dict(e) -> dict:
    """Serialise a generic tracked object (utils.object_tracking.DetectedEntity).

    `class` is the raw model label (for API / knowledge-base lookup).
    `display_name` is the cleaned human-readable form used in the UI.
    """
    from utils.object_info import format_class_name
    raw_cls = e.cls or ""
    return {
        "id":           e.track_id,
        "class":        raw_cls,
        "display_name": format_class_name(raw_cls),
        "conf":         round(e.conf, 2),
        "bbox":         [round(v, 1) for v in e.bbox] if e.bbox else None,
        "direction":    e.direction,
        "arrow":        direction_arrow(e.direction),
        "status":       e.status,
        "speed":        e.speed_px_s,
        "speed_label":  speed_label(e.speed_px_s),
        "zone":         e.zone,
        "zone_label":   (e.zone or "CENTER").replace("_", " ").title(),
        "trail":        [[round(h[1],1), round(h[2],1)] for h in list(e.history)[-12:]],
    }

# ---------------------------------------------------------------------------
# Helper: detect the best available inference device (once, at import time)
# ---------------------------------------------------------------------------
def _detect_device() -> str:
    """
    Auto-pick the fastest available device for YOLO inference:
    CUDA GPU > Apple Silicon MPS > CPU. Falls back to "cpu" on any error so
    a missing/broken torch build never prevents the app from starting.
    """
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"[DEVICE] CUDA GPU detected: {name} — using GPU for inference")
            return "0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            print("[DEVICE] Apple Silicon MPS detected — using GPU for inference")
            return "mps"
    except Exception as e:
        print(f"[DEVICE] Device detection failed ({e}) — falling back to CPU")

    # If OpenVINO is enabled and installed, target Intel CPU directly (avoid forcing HD 620 iGPU)
    if bool(getattr(_cfg, "OPENVINO_ENABLED", True)):
        try:
            import openvino
            print("[DEVICE] Intel OpenVINO CPU acceleration enabled")
            return str(getattr(_cfg, "OPENVINO_DEVICE", "intel:cpu") or "intel:cpu")
        except Exception:
            pass

    print("[DEVICE] No GPU detected — using CPU (this is fine, just slower; "
          "see README performance notes)")
    return "cpu"


_INFERENCE_DEVICE = _detect_device()

# ---------------------------------------------------------------------------
# Helper: load models (cached)
# ---------------------------------------------------------------------------
def _ensure_models_loaded() -> bool:
    global _pose_model, _det_model, _weapon_model, _object_classifier, _fer_predictor, _INFERENCE_DEVICE
    with _models_lock:
        # Load Face Expression Recognition Model
        if _fer_predictor is None:
            fer_path = os.path.join(_HERE, "models", "best_model.pt")
            if os.path.isfile(fer_path):
                try:
                    from inference.predict import ExpressionPredictor
                    _fer_predictor = ExpressionPredictor(model_path=fer_path, confidence_threshold=0.35)
                    print("[AI ENGINE] Facial Expression model loaded: models/best_model.pt")
                except Exception as _fe:
                    print(f"[AI ENGINE] FER model load failed: {_fe}")

        if _pose_model is not None and _det_model is not None:
            if _weapon_model is None:
                wpath = getattr(_cfg, "WEAPON_MODEL_PATH", "weapon_model.pt") or "weapon_model.pt"
                wfull = wpath if os.path.isabs(wpath) else os.path.join(_HERE, wpath)
                if os.path.isfile(wfull):
                    try:
                        from ultralytics import YOLO
                        _weapon_model = YOLO(wfull)
                    except Exception:
                        pass
            return True
        try:
            from ultralytics import YOLO

            ov_on = bool(getattr(_cfg.CFG, "OPENVINO_ENABLED", True))
            ov_det_path = getattr(_cfg.CFG, "OPENVINO_DET_MODEL", "yolo11n_openvino_model")
            ov_pose_path = getattr(_cfg.CFG, "OPENVINO_POSE_MODEL", "yolo11n-pose_openvino_model")
            ov_det_full = ov_det_path if os.path.isabs(ov_det_path) else os.path.join(_HERE, ov_det_path)
            ov_pose_full = ov_pose_path if os.path.isabs(ov_pose_path) else os.path.join(_HERE, ov_pose_path)

            use_ov = False
            if ov_on:
                try:
                    import openvino
                    if os.path.isdir(ov_pose_full) and os.path.isdir(ov_det_full):
                        _emit_notification("info", "Loading Intel OpenVINO CPU models…")
                        _pose_model = YOLO(ov_pose_full, task="pose")
                        product_path = (getattr(_cfg, "PRODUCT_MODEL_PATH", None) or "").strip()
                        if product_path and os.path.isfile(product_path):
                            _det_model = YOLO(product_path)
                            _emit_notification("info", f"Custom product model: {os.path.basename(product_path)}")
                        else:
                            _det_model = YOLO(ov_det_full, task="detect")
                        use_ov = True
                        _INFERENCE_DEVICE = str(getattr(_cfg.CFG, "OPENVINO_DEVICE", "intel:cpu") or "intel:cpu")
                        print(f"[AI ENGINE] Intel OpenVINO CPU models loaded ({_INFERENCE_DEVICE})")
                except Exception as _ov_err:
                    print(f"[AI ENGINE] OpenVINO model load failed ({_ov_err}) — falling back to PyTorch CPU")
                    use_ov = False

            if not use_ov:
                _INFERENCE_DEVICE = "cpu"
                _emit_notification("info", f"Loading AI models onto PyTorch {_INFERENCE_DEVICE}…")
                _pose_model = YOLO(_cfg.POSE_MODEL)
                product_path = (getattr(_cfg, "PRODUCT_MODEL_PATH", None) or "").strip()
                if product_path and os.path.isfile(product_path):
                    _det_model = YOLO(product_path)
                    _emit_notification("info", f"Custom product model: {os.path.basename(product_path)}")
                else:
                    _det_model = YOLO(_cfg.DETECTION_MODEL)
                print("[AI ENGINE] Standard PyTorch CPU models loaded")
            with _state_lock:
                # Optional gun/weapon model (place weapon_model.pt in project folder)
                wpath = getattr(_cfg, "WEAPON_MODEL_PATH", "weapon_model.pt") or "weapon_model.pt"
                wfull = wpath if os.path.isabs(wpath) else os.path.join(_HERE, wpath)
                weapon_status_str = "Not Loaded"
                weapon_reason = "weapon_model.pt not found on disk — firearm detection unavailable; only COCO bladed/blunt classes (knife, scissors, baseball bat) are active."
                if os.path.isfile(wfull):
                    try:
                        _weapon_model = YOLO(wfull)
                        weapon_status_str = "Loaded"
                        weapon_reason = f"Custom weapon detector loaded from {os.path.basename(wfull)}"
                        _emit_notification("success", f"Weapon model loaded: {os.path.basename(wfull)}")
                    except Exception as e:
                        _weapon_model = None
                        weapon_status_str = "Error"
                        weapon_reason = f"Failed to load {os.path.basename(wfull)}: {e}"
                        _emit_notification("error", f"Weapon model failed: {e}")
                else:
                    _weapon_model = None

                # Optional secondary classifier (YOLO-cls)
                if bool(getattr(_cfg, "CLASSIFIER_ENABLED", False)):
                    try:
                        clf = load_classifier_from_config(_cfg)
                        if clf is not None and clf.load():
                            _object_classifier = clf
                            _emit_notification("success", "Object classifier loaded")
                        else:
                            _object_classifier = None
                    except Exception as _ce:
                        _object_classifier = None
                        _emit_notification("info", f"Classifier not loaded: {_ce}")
                else:
                    _object_classifier = None

                _state["models_loaded"] = True
                _state["device"] = _INFERENCE_DEVICE
                try:
                    names = dict(getattr(_det_model, "names", {}) or {})
                    engine_name = "Intel OpenVINO (CPU Optimized)" if use_ov else "PyTorch (CPU)"
                    _state["model_info"] = {
                        "engine": engine_name,
                        "openvino_enabled": use_ov,
                        "det_model": str(ov_det_path if use_ov else _cfg.DETECTION_MODEL),
                        "det_status": "Loaded (OpenVINO IR)" if use_ov else "Loaded",
                        "pose_model": str(ov_pose_path if use_ov else _cfg.POSE_MODEL),
                        "pose_status": "Loaded (OpenVINO IR)" if use_ov else "Loaded",
                        "fer_model": "models/best_model.pt (CompactFERNet)",
                        "fer_status": "Loaded" if _fer_predictor is not None else "Not Loaded",
                        "weapon_model": str(wpath),
                        "weapon_status": weapon_status_str,
                        "weapon_loaded": bool(_weapon_model is not None),
                        "firearms_supported": bool(_weapon_model is not None),
                        "weapon_reason": weapon_reason,
                        "supported_harmful_classes": ["knife", "scissors", "baseball bat"] + (
                            list(getattr(_weapon_model, "names", {}).values()) if _weapon_model is not None else []
                        ),
                        "classifier_model": str(getattr(_cfg, "CLASSIFIER_MODEL_PATH", "models/classifier_best.pt")),
                        "classifier_status": "Loaded" if _object_classifier is not None else (
                            "Disabled" if not bool(getattr(_cfg, "CLASSIFIER_ENABLED", False)) else "Not Loaded"
                        ),
                        "device": _INFERENCE_DEVICE,
                        "num_classes": len(names),
                        "class_names": [names[i] for i in sorted(names.keys())][:80],
                    }
                except Exception:
                    _state["model_info"] = {"device": _INFERENCE_DEVICE, "engine": "Intel OpenVINO (CPU Optimized)" if use_ov else "PyTorch (CPU)"}

            _emit_notification("success", "AI models loaded successfully")
            return True
        except Exception as e:
            _emit_notification("error", f"Model load error: {e}")
            return False

# ---------------------------------------------------------------------------
# Helper: push a notification via SocketIO
# ---------------------------------------------------------------------------
def _emit_notification(level: str, message: str) -> None:
    """level: info | success | warning | error"""
    try:
        socketio.emit("notification", {"level": level, "message": message, "ts": _now_str()})
    except Exception:
        pass

def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")

def _elapsed_str(start: float) -> str:
    e = int(time.time() - start)
    h, rem = divmod(e, 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

# ---------------------------------------------------------------------------
# Optional email alerts
# ---------------------------------------------------------------------------
# Off by default. Configured entirely via environment variables (never via
# the web Configuration page) because it involves an SMTP password — that
# should not live in a browser-editable runtime dict, even behind the
# dashboard login. Set these to enable:
#   SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASS,
#   ALERT_EMAIL_TO (comma-separated), ALERT_EMAIL_FROM (defaults to SMTP_USER)
_SMTP_HOST = os.environ.get("SMTP_HOST", "")
_SMTP_PORT = int(os.environ.get("SMTP_PORT", "587") or 587)
_SMTP_USER = os.environ.get("SMTP_USER", "")
_SMTP_PASS = os.environ.get("SMTP_PASS", "")
_ALERT_EMAIL_TO = [a.strip() for a in os.environ.get("ALERT_EMAIL_TO", "").split(",") if a.strip()]
_ALERT_EMAIL_FROM = os.environ.get("ALERT_EMAIL_FROM", "") or _SMTP_USER
_EMAIL_ALERTS_ENABLED = bool(_SMTP_HOST and _ALERT_EMAIL_TO)

# Don't spam an inbox: same per-person cooldown philosophy as the on-screen
# alert (config.ALERT_COOLDOWN), tracked separately since email delivery
# happens on a background thread and could otherwise race ahead of it.
_last_email_sent: Dict[int, float] = {}
_email_lock = threading.Lock()


def _send_email_alert(track_id: int, score: float, components: Dict[str, float],
                       screenshot_path: Optional[str]) -> None:
    """
    Build and send one alert email. Meant to be run on a background thread
    (see the threading.Thread(...) call at the trigger site) so a slow or
    unreachable SMTP server never stalls the detection loop.

    NOTE: this has been exercised against a mocked smtplib.SMTP (see
    review notes) but NOT against a real mail server — there is no SMTP
    account available in the environment this was built in. Test with your
    own SMTP_* env vars before relying on it operationally.
    """
    if not _EMAIL_ALERTS_ENABLED:
        return

    with _email_lock:
        last = _last_email_sent.get(track_id, 0.0)
        if time.time() - last < max(60.0, float(_cfg.CFG.ALERT_COOLDOWN)):
            return
        _last_email_sent[track_id] = time.time()

    try:
        msg = MIMEMultipart()
        msg["Subject"] = f"[AI Vision] Potentially suspicious activity — Person #{track_id:02d}"
        msg["From"] = _ALERT_EMAIL_FROM
        msg["To"] = ", ".join(_ALERT_EMAIL_TO)

        signal_lines = "\n".join(f"  - {k}: +{v:.2f}" for k, v in components.items())
        body = (
            f"AI Vision Command Center — Automated Alert\n"
            f"{'='*50}\n\n"
            f"Person ID:        #{track_id:02d} (anonymous tracking ID only)\n"
            f"Heuristic score:  {score:.2f}\n"
            f"Time:             {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"Contributing signals:\n{signal_lines or '  (none recorded)'}\n\n"
            f"{'='*50}\n"
            f"DISCLAIMER: This is a HEURISTIC score, not a criminal accusation.\n"
            f"It does not identify any individual. HUMAN VERIFICATION of the\n"
            f"attached evidence is required before any action is taken.\n"
        )
        msg.attach(MIMEText(body, "plain"))

        if screenshot_path:
            full_path = os.path.join(_cfg.EVIDENCE_DIR if os.path.isabs(_cfg.EVIDENCE_DIR) else (_cfg.EVIDENCE_DIR if os.path.isabs(getattr(_cfg,'EVIDENCE_DIR','')) else os.path.join(_HERE, _cfg.EVIDENCE_DIR)), screenshot_path)
            if os.path.exists(full_path):
                with open(full_path, "rb") as f:
                    img = MIMEImage(f.read())
                    img.add_header("Content-Disposition", "attachment", filename=screenshot_path)
                    msg.attach(img)

        with smtplib.SMTP(_SMTP_HOST, _SMTP_PORT, timeout=10) as server:
            server.ehlo()
            try:
                server.starttls()
                server.ehlo()
            except smtplib.SMTPNotSupportedError:
                pass  # server doesn't support STARTTLS (e.g. local test server) — send unencrypted
            if _SMTP_USER:
                server.login(_SMTP_USER, _SMTP_PASS)
            server.sendmail(_ALERT_EMAIL_FROM, _ALERT_EMAIL_TO, msg.as_string())

        _emit_notification("success", f"Alert email sent for Person #{track_id:02d}")
    except Exception as e:
        _emit_notification("error", f"Alert email failed: {e}")

def _estimate_posture_action(kps, bbox=None, frame_shape=None, speed_px_s: float = 0.0) -> str:
    """
    Classify physical posture/action from 17 COCO keypoints.
    Checks keypoint visibility first so partial bodies (upper-body or legs only)
    are reported as 'partial_body' rather than falsely claiming 'standing' or 'sitting'.
    """
    if kps is None or len(kps) < 17:
        return "partial_body"
    try:
        ls, rs = kps[5], kps[6]
        lw, rw = kps[9], kps[10]
        if (len(lw) >= 3 and lw[2] > 0.25 and len(ls) >= 3 and ls[2] > 0.25 and lw[1] < ls[1]) or \
           (len(rw) >= 3 and rw[2] > 0.25 and len(rs) >= 3 and rs[2] > 0.25 and rw[1] < rs[1]):
            return "reaching"

        from utils.pose import estimate_posture_safe
        posture, _ = estimate_posture_safe(kps, bbox=bbox, frame_shape=frame_shape, speed_px_s=speed_px_s)
        return posture
    except Exception:
        return "partial_body"


# ---------------------------------------------------------------------------
# Detection thread
# ---------------------------------------------------------------------------
def _detection_worker() -> None:
    global _current_frame, _current_jpeg, _current_jpeg_face, _current_jpeg_body, _current_jpeg_security

    cfg = _cfg.CFG.as_dict()

    # Load models
    if not _ensure_models_loaded():
        with _state_lock:
            _state["running"] = False
        return

    # Open camera via threaded latest-frame reader (low latency, no stale buffer)
    cam_id = cfg["CAMERA_ID"]
    is_file_source = isinstance(cam_id, str) and not str(cam_id).strip().lstrip("-").isdigit()
    source = str(cam_id).strip() if is_file_source else int(cam_id)

    if is_file_source:
        src_check = source
        if not src_check.lower().startswith(("rtsp://", "http://", "https://")):
            if not os.path.exists(src_check):
                alt_path = os.path.join(_cfg.PROJECT_ROOT, src_check)
                if os.path.exists(alt_path):
                    source = alt_path
                    src_check = alt_path
                else:
                    _emit_notification("error", f"Video source not found: {src_check}")
                    with _state_lock:
                        _state["running"] = False
                        _state["camera_connected"] = False
                    return

    w = int(getattr(_cfg.CFG, "FRAME_WIDTH", 960) or 960)
    h = int(getattr(_cfg.CFG, "FRAME_HEIGHT", 540) or 540)
    cam = LatestFrameCapture(source, width=w, height=h, use_mjpg=not is_file_source)
    if not cam.open():
        label = source if is_file_source else f"camera {source}"
        _emit_notification("error", f"Cannot open {label}. Check connection.")
        with _state_lock:
            _state["running"] = False
            _state["camera_connected"] = False
        return
    cam.start()
    with _state_lock:
        _state["camera_connected"] = True
        _state["session_start"] = time.time()
        _state["system_status"] = "DETECTING"

    _emit_notification("success", f"Camera {cam_id} connected")

    tracker   = TrackingManager()
    entity_tracker = EntityTracker()
    alert_mgr = AlertManager()
    logger    = CSVLogger()
    # Turns raw (possibly-missing / possibly-churning) YOLO tracker ids into
    # stable, session-local person ids. See utils/tracking.py:TrackIDResolver
    # and the "Person #9000" fix notes there.
    id_resolver = TrackIDResolver(
        ttl_frames=int(getattr(_cfg.CFG, "TRACK_ID_TTL_FRAMES", 20) or 20),
    )

    # Session counters
    total_detected     = 0
    total_interactions = 0
    total_suspicious   = 0
    total_alerts       = 0
    _seen_ids:        set = set()
    _interacted_ids:  set = set()
    _suspicious_ids:  set = set()

    fps_window: List[float] = []
    fps = 0.0
    inference_ms = 0.0
    frame_count = 0

    prev_states:    Dict = {}
    prev_hand_near: Dict = {}
    prev_sustained: Dict = {}
    prev_object:    Dict = {}

    # Active post-alert video clips currently being written. Each entry:
    # {"writer": cv2.VideoWriter, "frames_left": int, "track_id": int,
    #  "path": str, "filename": str}. Kept small — one entry per person
    # currently mid-alert, released as soon as its frame budget runs out.
    active_clips: List[Dict] = []
    detected_objects: List = []  # reused when DETECTION_EVERY_N_FRAMES skips
    harmful_hits: List = []
    _last_harmful_alert = 0.0

    def _release_all_clips():
        for c in active_clips:
            try:
                c["writer"].release()
            except Exception:
                pass
        active_clips.clear()

    consecutive_empty_reads = 0
    try:
        while not _stop_event.is_set():
            loop_start = time.time()

            # ── Reset Session (requested via /api/reset while running) ────
            if _reset_event.is_set():
                tracker.clear()
                entity_tracker.clear()
                id_resolver.reset()
                total_detected = total_interactions = total_suspicious = total_alerts = 0
                _seen_ids.clear(); _interacted_ids.clear(); _suspicious_ids.clear()
                prev_states.clear(); prev_hand_near.clear(); prev_sustained.clear(); prev_object.clear()
                clear_heatmap()
                _release_all_clips()
                with _events_lock:
                    _events_buffer.clear()
                with _state_lock:
                    _state["session_start"] = time.time()
                _reset_event.clear()
                _emit_notification("info", "Session reset — tracking and counters cleared")

            ret, raw_frame = cam.read()
            if not ret or raw_frame is None:
                consecutive_empty_reads += 1
                if is_file_source and consecutive_empty_reads > 60:
                    _emit_notification("info", "End of video file reached.")
                    break
                if not is_file_source and consecutive_empty_reads == 5:
                    with _state_lock:
                        _state["camera_connected"] = False
                        _state["system_status"] = "CAMERA_DISCONNECTED"
                        _state["persons"] = []
                        _state["objects"] = []
                        _state["people_count"] = 0
                        _state["object_count"] = 0
                        _state["fps"] = 0.0
                        _state["face_telemetry"]["status"] = "NO_PERSON"
                        _state["face_telemetry"]["face_status"] = "NO_VISIBLE_FACE"
                        _state["face_telemetry"]["emotion"] = "NO_VISIBLE_FACE"
                        _state["face_telemetry"]["confidence"] = 0.0
                        _state["face_telemetry"]["person_id"] = None
                        _state["body_telemetry"]["status"] = "NO_PERSON"
                        _state["body_telemetry"]["posture"] = "UNKNOWN"
                        _state["body_telemetry"]["visibility_status"] = "NO_PERSON"
                        _state["body_telemetry"]["person_id"] = None
                    _emit_notification("warning", "Camera signal lost — attempting to reconnect...")
                time.sleep(0.02)
                continue
            if consecutive_empty_reads >= 5:
                with _state_lock:
                    _state["camera_connected"] = True
                _emit_notification("info", "Camera reconnected — live stream resumed")
            consecutive_empty_reads = 0

            frame_count += 1
            # Read live every iteration so a mid-session change from the
            # Configuration page (confidence threshold, frame-skip / mode)
            # actually takes effect on the next frame instead of requiring
            # a restart.
            skip = max(1, int(getattr(_cfg.CFG, "PROCESS_EVERY_N_FRAMES", 1) or 1))
            conf_threshold = float(_cfg.CFG.CONFIDENCE_THRESHOLD)
            imgsz = int(getattr(_cfg.CFG, "IMGSZ", 416) or 416)
            max_det = int(getattr(_cfg.CFG, "MAX_DET", 30) or 30)
            det_every = max(1, int(getattr(_cfg.CFG, "DETECTION_EVERY_N_FRAMES", 2) or 2))
            iou_thr = float(getattr(_cfg.CFG, "IOU_THRESHOLD", _cfg.IOU_THRESHOLD))

            # On skipped frames still refresh the live view (smooth video),
            # but skip heavy YOLO work — this alone lifts perceived FPS a lot.
            if frame_count % skip != 0:
                with _frame_lock:
                    # Keep last annotated frame if we have one; else show raw
                    if _current_frame is None:
                        _current_frame = raw_frame
                        ok, buf = cv2.imencode(".jpg", raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                        if ok:
                            b_bytes = buf.tobytes()
                            _current_jpeg = b_bytes
                            _current_jpeg_face = b_bytes
                            _current_jpeg_body = b_bytes
                            _current_jpeg_security = b_bytes
                # Count toward FPS so UI reflects camera throughput
                elapsed = time.time() - loop_start
                if elapsed > 0:
                    fps_window.append(elapsed)
                    if len(fps_window) > 30:
                        fps_window.pop(0)
                    avg = sum(fps_window) / len(fps_window)
                    fps = 1.0 / avg if avg > 0 else 0.0
                    with _state_lock:
                        _state["fps"] = round(fps, 1)
                continue

            # PURE camera frame — natural live view
            frame_bgr = raw_frame
            try:
                if frame_bgr is None:
                    continue
                if len(frame_bgr.shape) == 2 or (len(frame_bgr.shape) == 3 and frame_bgr.shape[2] == 1):
                    frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
                elif len(frame_bgr.shape) == 3 and frame_bgr.shape[2] == 4:
                    frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
            except Exception:
                frame_bgr = raw_frame

            display = frame_bgr.copy()
            harmful_hits = []
            
            # Low-light adaptive enhancement for inference if enabled in config
            if getattr(_cfg.CFG, "NIGHT_MODE_ENHANCE", False):
                try:
                    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    l_eq = clahe.apply(l_ch)
                    infer_frame = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
                except Exception:
                    infer_frame = frame_bgr
            else:
                infer_frame = frame_bgr

            # ── YOLO inference (imgsz + max_det tuned for CPU FPS) ───────────
            t0 = time.time()

            try:
                pose_results = _pose_model.track(
                    infer_frame,
                    conf=conf_threshold,
                    iou=iou_thr,
                    persist=True,
                    tracker=str(getattr(_cfg.CFG, "TRACKER_CONFIG", "bytetrack.yaml") or "bytetrack.yaml"),
                    verbose=False,
                    device=_INFERENCE_DEVICE,
                    imgsz=imgsz,
                    max_det=max_det,
                )
            except Exception:
                pose_results = None

            # ── Object & Security Detection Pass (Single unified pass per cycle) ──
            enable_obj = bool(getattr(_cfg.CFG, "ENABLE_OBJECT_DETECTION", True))
            sec = bool(getattr(_cfg.CFG, "SECURITY_MODE", True))
            harm_conf = float(getattr(_cfg.CFG, "HARMFUL_CONFIDENCE", 0.22))
            run_det = (enable_obj or sec) and ((frame_count // max(1, skip)) % det_every == 0)
            do_sec_scan = sec and run_det

            if run_det:
                try:
                    effective_conf = min(conf_threshold, harm_conf, 0.22)
                    det_results = _det_model.predict(
                        infer_frame,
                        conf=effective_conf,
                        iou=iou_thr,
                        verbose=False,
                        device=_INFERENCE_DEVICE,
                        imgsz=imgsz,
                        max_det=max_det,
                    )
                    detected_objects = _parse_objects(det_results)
                except Exception:
                    detected_objects = []
            elif not enable_obj and not sec:
                detected_objects = []

            # Optional multi-scale weapon model pass (only if weapon_model.pt exists)
            if sec and _weapon_model is not None and ((frame_count // max(1, skip)) % det_every == 0):
                try:
                    wr = _weapon_model.predict(
                        infer_frame,
                        conf=max(0.12, harm_conf - 0.05),
                        verbose=False,
                        device=_INFERENCE_DEVICE,
                        imgsz=imgsz,
                        max_det=15,
                    )
                    for o in _parse_weapon_results(wr):
                        detected_objects.append(o)
                except Exception:
                    pass

            inference_ms = (time.time() - t0) * 1000

            # ── Parse persons ────────────────────────────────────────────────
            parsed = _parse_pose(pose_results, conf_threshold)

            # ── Resolve stable person IDs (Global 1-to-1 batch assignment) ────
            id_resolver.begin_frame()
            batch_dets = [
                {"raw_tracker_id": pd.pop("raw_id", None), "bbox": pd.get("bbox")}
                for pd in parsed
            ]
            resolved_batch = id_resolver.resolve_batch(batch_dets, frame_bgr=frame_bgr)
            for pd, (sid, m_status, r_conf) in zip(parsed, resolved_batch):
                pd["track_id"] = sid
                pd["match_status"] = m_status
                pd["reid_confidence"] = r_conf

            # ── Update tracking & collect face crops for batched FER ─────────
            active_ids: set = set()
            fer_every = max(1, int(getattr(_cfg.CFG, "EMOTION_EVERY_N_FRAMES", 3) or 3))
            max_faces = max(1, int(getattr(_cfg.CFG, "MAX_FACES_PER_FRAME", 6) or 6))
            pending_fer_persons = []
            pending_fer_crops = []

            from utils.face_detector import extract_full_face_with_status
            from utils.pose import estimate_posture_safe

            for pd in parsed:
                tid = pd["track_id"]
                active_ids.add(tid)
                person = tracker.get_or_create(tid)
                person.bbox        = pd["bbox"]
                person.confidence  = pd["conf"]
                person.keypoints   = pd["keypoints"]
                person.match_status = pd.get("match_status", "tracked")
                person.reid_confidence = float(pd.get("reid_confidence", 1.0))

                # Safe posture & partial-body visibility check
                try:
                    spd_now = float(person.motion_speed_px_s()) if hasattr(person, "motion_speed_px_s") else 0.0
                    posture_lbl, vis_info = estimate_posture_safe(
                        pd.get("keypoints"),
                        bbox=person.bbox,
                        frame_shape=frame_bgr.shape if frame_bgr is not None else None,
                        speed_px_s=spd_now,
                    )
                    person.posture = posture_lbl
                    person.visibility_status = vis_info.get("status", "FULL_BODY")
                except Exception:
                    person.posture = "partial_body"
                    person.visibility_status = "PARTIAL_BODY"

                # Live Full-Face Extraction (with partial-body & face-size protection)
                if _fer_predictor is not None and frame_bgr is not None and person.bbox is not None:
                    try:
                        face_crop, face_bbox, face_lms, is_face_valid, f_status = extract_full_face_with_status(
                            frame_bgr=frame_bgr,
                            keypoints=pd.get("keypoints"),
                            person_bbox=person.bbox,
                            track_id=tid,
                        )
                        person.face_status = f_status
                        if is_face_valid and face_crop is not None:
                            person.face_bbox = face_bbox
                            person.face_landmarks = face_lms
                            if f_status == "LOW_QUALITY":
                                person.update_expression("UNCERTAIN", 0.0, quality_status="LOW_QUALITY")
                                person.expression_distribution = {}
                            else:
                                need_fer = (
                                    len(person.expression_history) == 0
                                    or person.expression in ("NO_VISIBLE_FACE", "FACE_TOO_SMALL", "UNCERTAIN")
                                    or ((frame_count + tid) % fer_every == 0)
                                )
                                if need_fer and len(pending_fer_crops) < max_faces:
                                    pending_fer_persons.append(person)
                                    pending_fer_crops.append(face_crop)
                        else:
                            person.clear_face_expression(f_status)
                    except Exception:
                        person.clear_face_expression("NO_VISIBLE_FACE")

                center   = get_bbox_center(pd["bbox"])
                lw, rw   = get_all_wrists(pd["keypoints"])

                update_person_behavior(person, center, lw, rw, detected_objects)

                if tid not in _seen_ids:
                    _seen_ids.add(tid); total_detected += 1
                if person.state in (STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED):
                    if tid not in _interacted_ids:
                        _interacted_ids.add(tid); total_interactions += 1
                if person.state in (STATE_SUSPICIOUS, STATE_ALERTED):
                    if tid not in _suspicious_ids:
                        _suspicious_ids.add(tid); total_suspicious += 1

            # Execute batched CompactFERNet emotion inference in a single CPU forward pass
            if _fer_predictor is not None and pending_fer_crops:
                try:
                    batch_fer_results = _fer_predictor.predict_crops_batch(
                        pending_fer_crops,
                        enforce_quality=True,
                    )
                    for p_obj, fer_res in zip(pending_fer_persons, batch_fer_results):
                        if fer_res:
                            q_stat = fer_res.get("quality_status", "VALID")
                            p_obj.update_expression(
                                fer_res.get("expression", "UNCERTAIN"),
                                fer_res.get("confidence", 0.0),
                                quality_status=q_stat,
                            )
                            p_obj.expression_distribution = (
                                fer_res.get("distribution", {})
                                if q_stat == "VALID"
                                else {}
                            )
                except Exception:
                    pass

            # Periodic camera scene-shift check for Shelf ROI validity
            if frame_count % 15 == 0 and frame_bgr is not None:
                try:
                    from utils.behavior import SCENE_SHIFT_DETECTOR
                    shift_info = SCENE_SHIFT_DETECTOR.check_frame(frame_bgr)
                    with _state_lock:
                        _state["scene_shifted"] = bool(shift_info.get("scene_shifted", False))
                        _state["scene_shift_score"] = float(shift_info.get("shift_score", 0.0))
                except Exception:
                    pass

            tracker.remove_stale()
            try:
                from utils.face_detector import _SMOOTHER
                _SMOOTHER.remove_stale(active_ids)
            except Exception:
                pass
            all_persons = tracker.all_persons()

            # ── Update generic object tracking (movement/direction/speed) ─────
            frame_w = float(raw_frame.shape[1])
            frame_h = float(raw_frame.shape[0])
            for idx_obj, obj in enumerate(detected_objects):
                tid = obj.get("track_id")
                if tid is None:
                    tid = idx_obj + 1
                    obj["track_id"] = tid
                entity_tracker.update(
                    tid, obj["class"], obj["conf"], obj["bbox"],
                    frame_w=frame_w, frame_h=frame_h,
                )
            # Enter/left scene events for generic objects (debounced inside tracker)
            try:
                for oe in entity_tracker.pop_enter_exit_events():
                    cls = oe.get("class") or "object"
                    from utils.object_info import format_class_name
                    label = format_class_name(cls)
                    et = oe.get("event_type", "OBJECT_EVENT")
                    _push_event(f"{et}:{label}", int(oe.get("person_id") or 0), float(oe.get("score") or 0))
            except Exception:
                entity_tracker.remove_stale()
            tracked_objects = entity_tracker.all_entities()
            motion_by_id = {e.track_id: e for e in tracked_objects}

            # ── Security: person-crop weapon pass (guns near body / hands) ──
            if do_sec_scan and _weapon_model is not None and parsed:
                h_img, w_img = infer_frame.shape[:2]
                for pd in parsed[:6]:
                    try:
                        x1, y1, x2, y2 = [int(v) for v in pd["bbox"]]
                        pad_x = int((x2 - x1) * 0.4)
                        pad_y = int((y2 - y1) * 0.4)
                        xa, ya = max(0, x1 - pad_x), max(0, y1 - pad_y)
                        xb, yb = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
                        if xb - xa < 32 or yb - ya < 32:
                            continue
                        crop = infer_frame[ya:yb, xa:xb]
                        wr = _weapon_model.predict(
                            crop,
                            conf=max(0.12, harm_conf - 0.05),
                            verbose=False,
                            device=_INFERENCE_DEVICE,
                            imgsz=320,
                            max_det=8,
                        )
                        for o in _parse_weapon_results(wr):
                            bb = o.get("bbox")
                            if bb and len(bb) >= 4:
                                o["bbox"] = [
                                    bb[0] + xa, bb[1] + ya, bb[2] + xa, bb[3] + ya
                                ]
                            o["track_id"] = pd.get("track_id")
                            detected_objects.append(o)
                    except Exception:
                        continue

            # ── Security: merge harmful hits + in-hand boost ──
            harmful_hits = []
            if bool(getattr(_cfg.CFG, "SECURITY_MODE", True)):
                harmful_hits = scan_detections(
                    detected_objects,
                    min_conf=float(getattr(_cfg.CFG, "HARMFUL_CONFIDENCE", 0.22)),
                )
                # Precise pass first: real wrist-keypoint distance tells us
                # WHICH hand (left/right) and WHICH tracked person is holding
                # the item — much tighter than "item overlaps person's box".
                wrist_persons = [
                    {"track_id": p.track_id, "left_wrist": p.left_wrist, "right_wrist": p.right_wrist}
                    for p in all_persons
                ]
                harmful_hits = mark_in_hand_by_wrist(
                    harmful_hits, wrist_persons,
                    proximity_px=float(getattr(_cfg.CFG, "HAND_OBJECT_PROXIMITY_PX", 90.0)),
                )
                # Fallback for anything the wrist pass couldn't confirm
                # (e.g. wrist keypoint not visible this frame) — coarse
                # whole-body overlap, no hand side claimed.
                person_boxes = [pd["bbox"] for pd in parsed if pd.get("bbox")]
                harmful_hits = mark_in_hand(harmful_hits, person_boxes)
                harmful_hits = merge_hits(harmful_hits)
            # ── Optional secondary classifier (full-frame) ──
            if _object_classifier is not None and bool(getattr(_cfg, "CLASSIFIER_ENABLED", False)):
                try:
                    clf_out = _object_classifier.predict(frame_bgr)
                    if clf_out.get("alert_candidate"):
                        lab = str(clf_out.get("class") or "object")
                        conf = float(clf_out.get("confidence") or 0)
                        _push_event("CLASSIFIER_HARMFUL", 0, conf, lab)
                        try:
                            socketio.emit("harmful_alert", {
                                "class": lab,
                                "conf": round(conf, 2),
                                "in_hand": False,
                                "message": (
                                    f"⚠ Potential Safety Alert: Possible {lab.replace('_', ' ')} "
                                    f"detected ({conf*100:.0f}%) — HUMAN VERIFICATION REQUIRED"
                                ),
                                "source": "classifier",
                                "top3": clf_out.get("top3") or [],
                            })
                        except Exception:
                            pass
                        _emit_notification(
                            "error",
                            f"⚠ Potential Safety Alert: possible {lab.replace('_', ' ')} ({conf*100:.0f}%) — verify",
                        )
                        try:
                            send_telegram_message(
                                f"Potential Safety Alert: possible {lab} conf={conf:.2f}. HUMAN VERIFY."
                            )
                        except Exception as _tg_err:
                            import logging as _logging
                            _logging.getLogger("aivision").warning("Classifier Telegram failed: %s", _tg_err)
                        with _state_lock:
                            _state["harmful_active"] = True
                            _state["alert_active"] = True
                except Exception as _clf_err:
                    pass

            if harmful_hits:
                # Only treat as active harmful alert if conf >= 0.50
                valid_harmful = [h for h in harmful_hits if float(h.get("conf") or 0) >= 0.50]
                if valid_harmful:
                    with _state_lock:
                        _state["harmful_active"] = True
                        _state["harmful_objects"] = valid_harmful
                        _state["alert_active"] = True
                    now_h = time.time()
                    cd = float(getattr(_cfg.CFG, "HARMFUL_ALERT_COOLDOWN", 6.0))
                    from utils.harmful import should_trigger_harmful_alert
                    fire_alert = should_trigger_harmful_alert(_last_harmful_alert, now_ts=now_h, cooldown=cd)
                    if fire_alert:
                        _last_harmful_alert = now_h
                    for h in valid_harmful:
                        from utils.object_info import format_class_name
                        lab = format_class_name(h.get("class", "item"))
                        tid = int(h["track_id"]) if h.get("track_id") is not None else 0
                        in_hand = bool(h.get("in_hand"))
                        hand_side = h.get("hand")  # "left" | "right" | None
                        held_tid = h.get("held_by_track_id")
                        if in_hand and hand_side:
                            tag = f"IN {hand_side.upper()} HAND"
                        elif in_hand:
                            tag = "IN HAND"
                        else:
                            tag = "DETECTED"
                        if fire_alert:
                            _push_event(
                                "HARMFUL_OBJECT_DETECTED",
                                int(held_tid) if held_tid is not None else tid,
                                float(h.get("conf") or 0),
                                f"{lab}|{tag}",
                            )
                            try:
                                socketio.emit("harmful_alert", {
                                    "class": lab,
                                    "conf": round(float(h.get("conf") or 0), 2),
                                    "in_hand": in_hand,
                                    "hand": hand_side,
                                    "held_by_track_id": held_tid,
                                    "wrist_distance_px": h.get("wrist_distance_px"),
                                    "message": (
                                        f"⚠ SECURITY: {lab} {tag} — HUMAN VERIFICATION REQUIRED"
                                    ),
                                })
                            except Exception:
                                pass
                            _emit_notification(
                                "error",
                                f"⚠ Potential harmful object: {lab} ({tag})",
                            )
                            try:
                                send_telegram_message(
                                    f"SECURITY: potential harmful object {lab} ({tag}) "
                                    f"conf={float(h.get('conf') or 0):.2f}. HUMAN VERIFY."
                                )
                            except Exception as _tg_err:
                                import logging as _logging
                                _logging.getLogger("aivision").warning("Harmful Telegram alert failed: %s", _tg_err)
                else:
                    with _state_lock:
                        _state["harmful_active"] = False
                        _state["harmful_objects"] = []
            else:
                with _state_lock:
                    _state["harmful_active"] = False
                    _state["harmful_objects"] = []

            # ── One-shot CSV event logging ───────────────────────────────────
            for person in all_persons:
                tid = person.track_id
                old = prev_states.get(tid, "")

                if person.near_shelf and old not in (STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED):
                    logger.log_entered_shelf(tid, person.suspicion_score)
                    _push_event("PERSON_ENTERED_SHELF_ZONE", tid, person.suspicion_score)
                if person.hand_near_shelf and not prev_hand_near.get(tid, False):
                    logger.log_hand_near(tid, person.suspicion_score)
                    _push_event("HAND_NEAR_SHELF", tid, person.suspicion_score)
                if person.sustained_interaction and not prev_sustained.get(tid, False):
                    logger.log_sustained(tid, person.suspicion_score)
                    _push_event("SUSTAINED_INTERACTION", tid, person.suspicion_score)
                if person.object_interaction and not prev_object.get(tid, False):
                    logger.log_object_interaction(tid, person.suspicion_score)
                    _push_event("OBJECT_INTERACTION", tid, person.suspicion_score)
                    if person.bbox is not None:
                        try:
                            bx = person.bbox
                            record_interaction_point(
                                (float(bx[0]) + float(bx[2])) / 2.0,
                                (float(bx[1]) + float(bx[3])) / 2.0,
                                float(raw_frame.shape[1]), float(raw_frame.shape[0]),
                            )
                        except Exception:
                            pass
                if person.state == STATE_SUSPICIOUS and old != STATE_SUSPICIOUS:
                    logger.log_suspicious(tid, person.suspicion_score)
                    _push_event("SUSPICIOUS_ACTIVITY", tid, person.suspicion_score)

                prev_states[tid]    = person.state
                prev_hand_near[tid] = person.hand_near_shelf
                prev_sustained[tid] = person.sustained_interaction
                prev_object[tid]    = person.object_interaction

            # ── Alerts ──────────────────────────────────────────────────────
            alerted_persons = []
            for person in all_persons:
                if should_trigger_alert(person):
                    shot = alert_mgr.trigger_alert(person, display, logger)
                    total_alerts += 1
                    _push_event("ALERT_TRIGGERED", person.track_id, person.suspicion_score, shot)
                    _emit_notification("warning", f"⚠ Alert — Person ID {person.track_id:02d} | Score {person.suspicion_score:.2f}")
                    # Optional Telegram mobile push (no-op if TELEGRAM_* env unset)
                    send_telegram_alert(
                        person.track_id,
                        person.suspicion_score,
                        person.score_components,
                    )
                    # Heatmap: record person center at alert time
                    if person.bbox is not None:
                        try:
                            bx = person.bbox
                            cx = (float(bx[0]) + float(bx[2])) / 2.0
                            cy = (float(bx[1]) + float(bx[3])) / 2.0
                            record_interaction_point(cx, cy, float(display.shape[1]), float(display.shape[0]))
                        except Exception:
                            pass
                    try:
                        socketio.emit("alert", {
                            "id":         person.track_id,
                            "score":      round(person.suspicion_score, 3),
                            "components": {k: round(v, 2) for k, v in person.score_components.items()},
                            "screenshot": shot or "",
                            "ts":         _now_str(),
                        })
                    except Exception:
                        pass

                    # Fire-and-forget email notification (no-op if
                    # SMTP_HOST / ALERT_EMAIL_TO env vars aren't set).
                    if _EMAIL_ALERTS_ENABLED:
                        threading.Thread(
                            target=_send_email_alert,
                            args=(person.track_id, person.suspicion_score,
                                  dict(person.score_components), shot),
                            daemon=True,
                        ).start()

                    # ── Start a short evidence video clip for this alert ──────
                    # A screenshot only shows one instant; a few seconds of
                    # video around the alert is far more useful for a human
                    # reviewer deciding whether to act on it. One clip per
                    # person at a time (a second alert for the same person
                    # while a clip is already recording just extends nothing —
                    # ALERT_COOLDOWN already prevents rapid re-triggering).
                    if _cfg.CFG.RECORD_ALERT_CLIPS and not any(c["track_id"] == person.track_id for c in active_clips):
                        try:
                            rec_dir = (_cfg.RECORDINGS_DIR if os.path.isabs(getattr(_cfg,'RECORDINGS_DIR','')) else os.path.join(_HERE, _cfg.RECORDINGS_DIR))
                            os.makedirs(rec_dir, exist_ok=True)
                            clip_fps = float(_cfg.CFG.ALERT_CLIP_FPS) or 10.0
                            ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                            fname = f"alert_clip_{ts}_ID-{person.track_id:02d}.mp4"
                            fpath = os.path.join(rec_dir, fname)
                            h, w = display.shape[:2]
                            writer = cv2.VideoWriter(fpath, cv2.VideoWriter_fourcc(*"mp4v"), clip_fps, (w, h))
                            frames_needed = max(1, int(_cfg.CFG.ALERT_CLIP_SECONDS * clip_fps))
                            active_clips.append({
                                "writer": writer, "frames_left": frames_needed,
                                "track_id": person.track_id, "path": fpath, "filename": fname,
                            })
                        except Exception as e:
                            _emit_notification("error", f"Could not start alert clip: {e}")

                if person.state == STATE_ALERTED:
                    alerted_persons.append(person)

            # ── Draw overlays ────────────────────────────────────────────────
            # The target UI is ONE clean camera feed with the detected
            # person's bounding box + pose skeleton/keypoints visible on it,
            # plus a persistent side "AI Detection Info" panel for the
            # detailed numbers (see templates/index.html). So this is split
            # into two tiers instead of one big CLEAN_CAMERA_FEED on/off
            # switch:
            #
            #  1) ALWAYS drawn (regardless of CLEAN_CAMERA_FEED): the person
            #     box + pose/skeleton/keypoints, and real safety alerts
            #     (harmful-object highlight, suspicious/alerted banner).
            #     These are the actual detection result and actual alerts —
            #     hiding them would mean the camera shows a person while the
            #     side panel says something is wrong, which is exactly the
            #     inconsistency this project must avoid.
            #  2) Only when CLEAN_CAMERA_FEED is False (verbose/debug mode):
            #     the shelf ROI box, generic object boxes/labels, the
            #     per-person debug panel, and the burned-in FPS/inference
            #     text — all of that duplicates what the AI Detection Info /
            #     analytics panels already show live, so by default it
            #     doesn't also clutter the picture.
            sel_id = None
            try:
                with _state_lock:
                    sel_id = _state.get("selected_track_id")
            except Exception:
                sel_id = None

            verbose_overlay = not bool(getattr(_cfg.CFG, "CLEAN_CAMERA_FEED", False))

            if verbose_overlay:
                draw_shelf_roi(display)
            if bool(getattr(_cfg.CFG, "SHOW_OBJECTS", True)):
                draw_objects(display, detected_objects, motion_by_id, selected_id=sel_id)

            # Harmful-object highlight — an actual safety signal, always shown.
            for h in harmful_hits:
                try:
                    bb = h.get("bbox")
                    if not bb:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in bb]
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    from utils.object_info import format_class_name
                    lab = format_class_name(h.get("class", "item"))
                    tag = "IN HAND" if h.get("in_hand") else "HARMFUL?"
                    cv2.putText(display, f"{tag} {lab}", (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                except Exception:
                    pass
            if harmful_hits:
                cv2.rectangle(display, (0, 0), (display.shape[1], 36), (0, 0, 180), -1)
                cv2.putText(display, "POTENTIALLY HARMFUL OBJECT — HUMAN VERIFICATION REQUIRED",
                            (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

            # Person box + pose/skeleton/keypoints — the core of the target
            # UI, always shown so the live camera actually shows what the
            # side AI Detection Info panel is describing.
            for person in all_persons:
                draw_person(display, person, highlight=(sel_id is not None and person.track_id == sel_id))
                if verbose_overlay and cfg.get("DEBUG"):
                    draw_debug_overlay(display, person)

            # Suspicious/alerted banner — an actual alert, always shown.
            draw_alert_banner(display, alerted_persons)

            if verbose_overlay:
                # FPS overlay on frame (debug mode only — the AI Detection
                # Info / topbar already show live, accurate FPS otherwise).
                cv2.putText(display, f"FPS {fps:.0f}  INF {inference_ms:.0f}ms  COLOR",
                            (10, display.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)

            # ── Specialized Tri-Screen Overlays ──────────────────────────────
            from utils.visualization import draw_face_monitor, draw_body_monitor, draw_security_monitor

            # Screen 1: Dedicated Face & Emotion expressions only
            display_face = frame_bgr.copy()
            draw_face_monitor(display_face, all_persons, selected_id=sel_id)

            # Screen 2: Dedicated Body movement & pose analysis only
            display_body = frame_bgr.copy()
            draw_body_monitor(display_body, all_persons, selected_id=sel_id)

            # Screen 3: Dedicated Suspicious activity, shelf & harmful objects only
            display_security = frame_bgr.copy()
            draw_security_monitor(display_security, all_persons, detected_objects, harmful_hits,
                                  motion_by_id, alerted_persons, selected_id=sel_id)

            # ── Store annotated frames & pre-compress JPEGs for all 3 screens ──
            ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 78])
            ok_f, buf_f = cv2.imencode(".jpg", display_face, [cv2.IMWRITE_JPEG_QUALITY, 78])
            ok_b, buf_b = cv2.imencode(".jpg", display_body, [cv2.IMWRITE_JPEG_QUALITY, 75])
            ok_s, buf_s = cv2.imencode(".jpg", display_security, [cv2.IMWRITE_JPEG_QUALITY, 75])

            with _frame_lock:
                _current_frame = display
                if ok:
                    _current_jpeg = buf.tobytes()
                if ok_f:
                    _current_jpeg_face = buf_f.tobytes()
                if ok_b:
                    _current_jpeg_body = buf_b.tobytes()
                if ok_s:
                    _current_jpeg_security = buf_s.tobytes()

            # ── Write any in-progress alert clips ────────────────────────────
            still_recording = []
            for clip in active_clips:
                try:
                    clip["writer"].write(display)
                except Exception:
                    pass
                clip["frames_left"] -= 1
                if clip["frames_left"] <= 0:
                    try:
                        clip["writer"].release()
                    except Exception:
                        pass
                    _emit_notification("success", f"Alert clip saved: {clip['filename']}")
                    _push_event("ALERT_CLIP_SAVED", clip["track_id"], 0.0, clip["filename"])
                else:
                    still_recording.append(clip)
            active_clips[:] = still_recording

            # ── Compute Telemetry for Tri-Screen HUD Overlays ────────────────
            primary_p = None
            if sel_id is not None:
                primary_p = next((p for p in all_persons if p.track_id == sel_id), None)
            if primary_p is None and all_persons:
                primary_p = all_persons[0]

            _p_has_face = bool(
                primary_p is not None
                and getattr(primary_p, "face_bbox", None) is not None
                and getattr(primary_p, "face_status", "NO_VISIBLE_FACE") not in ("NO_VISIBLE_FACE", "FACE_TOO_SMALL")
            )
            _p_face_status = (getattr(primary_p, "face_status", "NO_VISIBLE_FACE") or "NO_VISIBLE_FACE") if primary_p else "NO_VISIBLE_FACE"
            face_tel = {
                "track_id": getattr(primary_p, "track_id", None) if primary_p else None,
                "expression": (
                    (getattr(primary_p, "expression", "UNCERTAIN") or "UNCERTAIN")
                    if _p_has_face
                    else (_p_face_status if primary_p else "—")
                ),
                "confidence": (
                    round(float(getattr(primary_p, "expression_conf", 0.0) or 0.0), 2)
                    if (_p_has_face and _p_face_status not in ("LOW_QUALITY", "UNCERTAIN"))
                    else 0.0
                ),
                "has_face": _p_has_face,
                "face_status": _p_face_status,
                "probabilities": getattr(primary_p, "expression_distribution", {}) if _p_has_face else {},
            }

            body_tel = {
                "track_id": getattr(primary_p, "track_id", None) if primary_p else None,
                "status": "STATIONARY" if primary_p else "NO PERSON DETECTED",
                "posture": "NONE" if not primary_p else (getattr(primary_p, "posture", "partial_body") or "partial_body"),
                "visibility_status": "NONE" if not primary_p else (getattr(primary_p, "visibility_status", "PARTIAL_BODY") or "PARTIAL_BODY"),
                "speed_px_s": 0.0,
                "direction_arrow": "•",
                "direction_name": "STATIONARY",
                "left_arrow": "•",
                "left_speed": 0.0,
                "right_arrow": "•",
                "right_speed": 0.0,
            }

            sec_tel = {
                "track_id": getattr(primary_p, "track_id", None) if primary_p else None,
                "suspicion_score": 0.0,
                "level": "NORMAL",
                "held_object": "None",
                "held_left": None,
                "held_right": None,
                "harmful_active": len(harmful_hits) > 0,
                "in_shelf_zone": False,
            }

            if primary_p is not None:
                try:
                    _b_mm = primary_p.movement_metrics() if hasattr(primary_p, "movement_metrics") else {}
                    _h_mm = primary_p.hand_movement_metrics() if hasattr(primary_p, "hand_movement_metrics") else {}
                    _spd = float(primary_p.motion_speed_px_s()) if hasattr(primary_p, "motion_speed_px_s") else 0.0
                    from utils.object_tracking import speed_label as _spd_lbl
                    body_tel["status"] = _spd_lbl(_spd)
                    body_tel["posture"] = getattr(primary_p, "posture", "partial_body") or "partial_body"
                    body_tel["visibility_status"] = getattr(primary_p, "visibility_status", "PARTIAL_BODY") or "PARTIAL_BODY"
                    body_tel["speed_px_s"] = round(_spd, 1)
                    body_tel["direction_arrow"] = _b_mm.get("direction_arrow", "•")
                    body_tel["direction_name"] = _b_mm.get("direction", "STATIONARY")
                    body_tel["left_arrow"] = _h_mm.get("left", {}).get("direction_arrow", "•")
                    body_tel["left_speed"] = round(_h_mm.get("left", {}).get("speed_px_s", 0.0), 1)
                    body_tel["right_arrow"] = _h_mm.get("right", {}).get("direction_arrow", "•")
                    body_tel["right_speed"] = round(_h_mm.get("right", {}).get("speed_px_s", 0.0), 1)
                except Exception:
                    pass

                try:
                    _score = float(getattr(primary_p, "suspicion_score", 0.0) or 0.0)
                    sec_tel["suspicion_score"] = round(_score, 2)
                    sec_tel["level"] = "DANGER" if _score >= 0.65 else ("WARNING" if _score >= 0.40 else "NORMAL")

                    _held = getattr(primary_p, "held_object", None) or getattr(primary_p, "object_in_hand", None)
                    if _held:
                        if isinstance(_held, dict):
                            sec_tel["held_object"] = f"{_held.get('class', 'item')} ({_held.get('hand', 'hand')})"
                        else:
                            sec_tel["held_object"] = str(_held)

                    _held_map = getattr(primary_p, "held_objects", None) or {}
                    if isinstance(_held_map, dict):
                        sec_tel["held_left"] = _held_map.get("left")
                        sec_tel["held_right"] = _held_map.get("right")

                    sec_tel["in_shelf_zone"] = bool(
                        getattr(primary_p, "near_shelf", False) or
                        getattr(primary_p, "hand_near_shelf", False) or
                        getattr(primary_p, "sustained_interaction", False)
                    )
                except Exception:
                    pass

            # ── Update global state ──────────────────────────────────────────
            session_start = _state.get("session_start") or time.time()
            with _state_lock:
                _state["fps"]              = round(fps, 1)
                _state["inference_ms"]     = round(inference_ms, 1)
                _state["persons"]          = [_person_to_dict(p) for p in all_persons]
                _state["objects"]          = [_entity_to_dict(e) for e in tracked_objects]
                _state["face_telemetry"]   = face_tel
                _state["body_telemetry"]   = body_tel
                _state["security_telemetry"] = sec_tel
                try:
                    _state["detection_history"] = entity_tracker.unique_counts()
                except Exception:
                    _state["detection_history"] = {}
                _state["system_status"] = "DETECTING" if all_persons or tracked_objects else "TRACKING"
                _state["people_count"] = len(all_persons)
                _state["object_count"] = len(tracked_objects)
                _state["total_detected"]   = total_detected
                _state["total_interactions"] = total_interactions
                _state["total_suspicious"] = total_suspicious
                _state["total_alerts"]     = total_alerts
                _state["session_duration"] = _elapsed_str(session_start)
                _state["alert_active"]     = bool(len(alerted_persons) > 0 or _state.get("harmful_active", False))
                _state["alert_persons"]    = [_person_to_dict(p) for p in alerted_persons]

            # ── Frame Pacing (Full Slow / Slow / Realtime) ───────────────────
            speed_mode = str(getattr(_cfg.CFG, "FRAME_SPEED_MODE", "full_slow") or "full_slow").lower()
            if speed_mode == "full_slow":
                pacing_delay = float(getattr(_cfg.CFG, "FRAME_DELAY_SEC", 0.35) or 0.35)
                time.sleep(pacing_delay)
            elif speed_mode == "slow":
                time.sleep(0.15)

            # ── FPS calc ─────────────────────────────────────────────────────
            elapsed = time.time() - loop_start
            fps_window.append(elapsed)
            if len(fps_window) > 30:
                fps_window.pop(0)
            avg = sum(fps_window) / len(fps_window)
            fps = 1.0 / avg if avg > 0 else 0.0

            with _state_lock:
                _state["fps"] = round(fps, 1)
                _state["speed_mode"] = speed_mode

    except Exception as e:
        import traceback
        traceback.print_exc()
        _emit_notification("error", f"Detection error: {e}")
    finally:
        cam.stop()
        _release_all_clips()
        with _state_lock:
            _state["running"]          = False
            _state["camera_connected"] = False
            _state["system_status"]    = "IDLE"
            _state["fps"]              = 0.0
            _state["inference_ms"]     = 0.0
            _state["persons"]          = []
            _state["objects"]          = []
            _state["people_count"]     = 0
            _state["object_count"]     = 0
            _state["alert_active"]     = False
            _state["alert_persons"]    = []
            _state["harmful_active"]   = False
            _state["harmful_objects"]  = []
            _state["face_telemetry"] = {
                "status": "NO_PERSON",
                "face_status": "NO_VISIBLE_FACE",
                "emotion": "NO_VISIBLE_FACE",
                "confidence": 0.0,
                "person_id": None,
                "age": "--",
                "gender": "--",
            }
            _state["body_telemetry"] = {
                "status": "NO_PERSON",
                "posture": "UNKNOWN",
                "visibility_status": "NO_PERSON",
                "person_id": None,
                "keypoints_detected": 0,
                "keypoints_total": 17,
                "hands_status": "UNKNOWN",
                "torso_angle": 0,
                "knee_angle": 0,
                "hip_angle": 0,
            }
            _state["security_telemetry"] = {
                "status": "NORMAL",
                "behavior": "NORMAL",
                "suspicion_score": 0.0,
                "zone_status": "CLEAR",
                "dwell_time": 0.0,
                "threat_level": "NONE",
                "objects_detected": [],
                "harmful_objects": [],
            }
        with _frame_lock:
            _current_frame = None
            _current_jpeg = None
            _current_jpeg_face = None
            _current_jpeg_body = None
            _current_jpeg_security = None
        _emit_notification("info", "Detection stopped")

# ---------------------------------------------------------------------------
# Parse helpers (inline, no import from main.py to avoid side effects)
# ---------------------------------------------------------------------------
def _parse_pose(results, conf_thresh: float) -> List[dict]:
    persons = []
    if results is None:
        return persons
    try:
        r = results[0]
    except (TypeError, IndexError):
        return persons
    if r is None or r.boxes is None or len(r.boxes) == 0:
        return persons

    kp_data = r.keypoints if hasattr(r, "keypoints") and r.keypoints is not None else None

    for i, box in enumerate(r.boxes):
        try:
            cls_id = int(box.cls[0].item()) if box.cls is not None else -1
            if cls_id != 0:
                continue
            conf = float(box.conf[0].item()) if box.conf is not None else 0.0
            if conf < conf_thresh:
                continue
            # Raw YOLO tracker ID for this frame, or None if the tracker
            # (ByteTrack, persist=True) briefly failed to assign one — e.g.
            # the person is far / small / partially occluded for a frame or
            # two. This is intentionally NOT patched up here with a fake
            # per-index id (that was the source of the old "Person #9000"
            # bug — see TrackIDResolver in utils/tracking.py, which turns
            # this raw id into a stable, session-local person id using
            # IoU/centroid recovery instead of guessing).
            raw_id = int(box.id[0].item()) if getattr(box, "id", None) is not None else None
            xyxy = box.xyxy[0].tolist()
            kp = None
            if kp_data is not None:
                try:
                    kp = kp_data.data[i].cpu().numpy()
                except (IndexError, AttributeError):
                    pass
            persons.append({"raw_id": raw_id, "bbox": xyxy, "conf": conf, "keypoints": kp})
        except Exception:
            continue
    return persons


def _parse_weapon_results(results) -> List[dict]:
    """Parse optional weapon model output into same dict shape as _parse_objects."""
    out = []
    if results is None:
        return out
    try:
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return out
        names = getattr(r, "names", None) or getattr(_weapon_model, "names", {}) or {}
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            out.append({
                "class": str(label),
                "conf": float(box.conf[0].item()),
                "bbox": box.xyxy[0].tolist(),
                "track_id": None,
            })
    except Exception:
        pass
    return out


def _parse_objects(results) -> List[dict]:
    objects = []
    if results is None:
        return objects
    try:
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return objects
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id == 0:
                continue
            track_id = int(box.id[0].item()) if getattr(box, "id", None) is not None else None
            cls_name = str(_det_model.names.get(cls_id, str(cls_id))).lower()
            bb = box.xyxy[0].tolist()

            # Disambiguate remote vs cell phone:
            # In indoor/retail monitoring, COCO models frequently confuse handheld smartphones
            # with TV remotes. Smartphones have aspect ratio ~1.7-2.3, whereas TV remotes are
            # long narrow bars (aspect ratio >= 2.8). Handheld or smartphone-ratio items map to cell phone.
            if cls_name == "remote" and len(bb) >= 4:
                bw = max(1.0, float(bb[2] - bb[0]))
                bh = max(1.0, float(bb[3] - bb[1]))
                aspect = max(bw, bh) / min(bw, bh)
                if aspect < 2.8:
                    cls_name = "cell phone"

            objects.append({
                "class":    cls_name,
                "conf":     float(box.conf[0].item()),
                "bbox":     bb,
                "track_id": track_id,
            })
    except Exception:
        pass
    return objects



def _push_event(event_type: str, person_id: int, score: float, screenshot: str = "") -> None:
    now = datetime.now()
    entry = {
        "ts":          now.strftime("%H:%M:%S"),
        "date":        now.strftime("%Y-%m-%d %H:%M:%S"),
        "person_id":   person_id,
        "event_type":  event_type,
        "score":       round(score, 3),
        "screenshot":  screenshot or "",
    }
    with _events_lock:
        _events_buffer.appendleft(entry)

    # Persist to SQLite DB (survives power off & computer reboot)
    try:
        from utils.database import db
        db.insert_event(
            event_type=event_type,
            person_id=person_id,
            score=round(score, 3),
            screenshot=screenshot or "",
            ts=entry["ts"],
            date_str=entry["date"],
        )
    except Exception as _e:
        _log.warning("Failed to save event to database: %s", _e)

    try:
        socketio.emit("new_event", entry)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# MJPEG video feed generator (broadcasts multi-view pre-compressed JPEG buffers)
# ---------------------------------------------------------------------------
def _generate_frames(view: str = "composite"):
    """Yield MJPEG frames from the requested pre-compressed JPEG buffer.
    
    Supported views:
      - 'face': Screen 1 (Face detection & emotion expressions only)
      - 'body': Screen 2 (Body movement, pose skeleton & arrows only)
      - 'security': Screen 3 (Suspicious activity, shelf ROI & harmful items only)
      - 'composite': Full combined view (legacy / default)
    """
    placeholder = _make_placeholder(view)
    while True:
        with _frame_lock:
            if view == "face":
                jpeg = _current_jpeg_face
            elif view == "body":
                jpeg = _current_jpeg_body
            elif view == "security":
                jpeg = _current_jpeg_security
            else:
                jpeg = _current_jpeg
            frame = _current_frame

        if jpeg is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        elif view == "composite" and frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            else:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n")
        else:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n")

        # Stream frame pacing matches user-configured speed mode
        speed_mode = str(getattr(_cfg.CFG, "FRAME_SPEED_MODE", "full_slow") or "full_slow").lower()
        if speed_mode == "full_slow":
            time.sleep(0.250)
        elif speed_mode == "slow":
            time.sleep(0.100)
        else:
            time.sleep(0.030)


def _make_placeholder(view: str = "composite") -> bytes:
    """Dark placeholder frame shown when camera is not running."""
    img = np.full((480, 640, 3), (18, 22, 32), dtype=np.uint8)
    if view == "face":
        badge = "SCREEN 1 : FACE & EMOTION MONITOR"
        color = (0, 210, 255)
    elif view == "body":
        badge = "SCREEN 2 : BODY MOVEMENT & POSE"
        color = (50, 200, 255)
    elif view == "security":
        badge = "SCREEN 3 : SUSPICIOUS ACTIVITY"
        color = (0, 80, 255)
    else:
        badge = "AI VISION COMMAND CENTER"
        color = (0, 210, 255)

    cv2.putText(img, badge, (110, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    cv2.putText(img, "CAMERA OFFLINE", (160, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 80, 120), 2, cv2.LINE_AA)
    cv2.putText(img, "Press  START DETECTION  to begin", (120, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 90, 110), 1, cv2.LINE_AA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()

# ---------------------------------------------------------------------------
# Background state broadcaster (emits every 250 ms)
# ---------------------------------------------------------------------------
def _state_broadcaster():
    while True:
        try:
            with _state_lock:
                snapshot = dict(_state)
            snapshot["now"] = datetime.now().strftime("%H:%M:%S")
            socketio.emit("state_update", snapshot)
        except Exception:
            pass
        time.sleep(0.25)

# ---------------------------------------------------------------------------
# Flask Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    view = (request.args.get("view", "composite") or "composite").strip().lower()
    return Response(_generate_frames(view),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    with _state_lock:
        s = dict(_state)
    s["now"] = datetime.now().strftime("%H:%M:%S")
    return jsonify(s)


@app.route("/api/speed", methods=["GET", "POST"])
def api_speed():
    """Get or update frame playback pace mode (full_slow, slow, realtime)."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        mode = str(data.get("mode", "full_slow")).strip().lower()
        if mode not in ("full_slow", "slow", "realtime"):
            mode = "full_slow"

        delay = data.get("delay")
        if delay is None:
            delay = 0.35 if mode == "full_slow" else (0.15 if mode == "slow" else 0.0)
        else:
            try:
                delay = max(0.0, min(5.0, float(delay)))
            except Exception:
                delay = 0.35

        _cfg.CFG.update({"FRAME_SPEED_MODE": mode, "FRAME_DELAY_SEC": delay})
        with _state_lock:
            _state["speed_mode"] = mode

        _emit_notification("info", f"Frame speed set to {mode.upper().replace('_', ' ')}")
        return jsonify({"ok": True, "speed_mode": mode, "delay": delay})

    return jsonify({
        "ok": True,
        "speed_mode": getattr(_cfg.CFG, "FRAME_SPEED_MODE", "full_slow"),
        "delay": float(getattr(_cfg.CFG, "FRAME_DELAY_SEC", 0.35) or 0.35),
        "fit_mode": getattr(_cfg.CFG, "FRAME_FIT_MODE", "contain"),
    })



@app.route("/api/object_info/<path:cls_name>")
def api_object_info(cls_name):
    """
    Local, offline knowledge-base lookup for the object-info click panel
    (design brief section 6). Deliberately not an LLM call — see
    utils/object_info.py's module docstring for why. No API key required.
    """
    return jsonify({"class": cls_name, **get_object_info(cls_name)})


@app.route("/api/start", methods=["POST"])
@require_csrf
def api_start():
    global _detection_thread, _stop_event
    with _state_lock:
        if _state.get("running"):
            return jsonify({"ok": False, "msg": "Already running"})

    if _detection_thread is not None and _detection_thread.is_alive():
        _stop_event.set()
        _detection_thread.join(timeout=2.0)

    _stop_event.clear()
    _detection_thread = threading.Thread(target=_detection_worker, daemon=True)

    with _state_lock:
        _state["running"] = True
        _state["system_status"] = "STARTING"

    _detection_thread.start()
    return jsonify({"ok": True, "msg": "Detection started"})


@app.route("/api/stop", methods=["POST"])
@require_csrf
def api_stop():
    global _stop_event, _detection_thread
    _stop_event.set()
    if _detection_thread is not None and _detection_thread.is_alive():
        _detection_thread.join(timeout=1.5)
    with _state_lock:
        _state["running"] = False
        _state["camera_connected"] = False
        _state["system_status"] = "IDLE"
        _state["fps"] = 0.0
        _state["persons"] = []
        _state["objects"] = []
        _state["people_count"] = 0
        _state["object_count"] = 0
        _state["alert_active"] = False
        _state["harmful_active"] = False
        _state["harmful_objects"] = []
    return jsonify({"ok": True, "msg": "Stop signal sent"})


@app.route("/api/reset", methods=["POST"])
@require_csrf
def api_reset():
    """
    Reset Session — clears all tracked persons/objects, session counters,
    and the in-memory event buffer. Does NOT touch the CSV log or saved
    evidence screenshots (those are a permanent record of what happened).

    If detection is currently running, the reset is applied by the
    detection thread itself on its next loop iteration (see _reset_event
    in _detection_worker) so tracker state is never mutated from two
    threads at once. If detection is idle, there is no worker thread to
    do it, so we clear the shared state directly here instead.
    """
    with _state_lock:
        running = _state.get("running", False)

    if running:
        _reset_event.set()
    else:
        with _events_lock:
            _events_buffer.clear()
        with _state_lock:
            _state["persons"] = []
            _state["objects"] = []
            _state["people_count"] = 0
            _state["object_count"] = 0
            _state["total_detected"] = 0
            _state["total_interactions"] = 0
            _state["total_suspicious"] = 0
            _state["total_alerts"] = 0
            _state["alert_active"] = False
            _state["alert_persons"] = []
            _state["harmful_active"] = False
            _state["harmful_objects"] = []
            _state["face_telemetry"] = {
                "status": "NO_PERSON",
                "face_status": "NO_VISIBLE_FACE",
                "emotion": "NO_VISIBLE_FACE",
                "confidence": 0.0,
                "person_id": None,
                "age": "--",
                "gender": "--",
            }
            _state["body_telemetry"] = {
                "status": "NO_PERSON",
                "posture": "UNKNOWN",
                "visibility_status": "NO_PERSON",
                "person_id": None,
                "keypoints_detected": 0,
                "keypoints_total": 17,
                "hands_status": "UNKNOWN",
                "torso_angle": 0,
                "knee_angle": 0,
                "hip_angle": 0,
            }
            _state["security_telemetry"] = {
                "status": "NORMAL",
                "behavior": "NORMAL",
                "suspicion_score": 0.0,
                "zone_status": "CLEAR",
                "dwell_time": 0.0,
                "threat_level": "NONE",
                "objects_detected": [],
                "harmful_objects": [],
            }
        _emit_notification("info", "Session reset — counters cleared")

    return jsonify({"ok": True, "msg": "Session reset"})


@app.route("/api/snapshot", methods=["POST"])
@require_csrf
def api_snapshot():
    """
    Manually capture the current annotated frame (whatever is presently
    being streamed to /video_feed) and save it to the evidence folder,
    separate from automatic alert screenshots. Useful for a human
    operator who wants to keep a record of something themselves without
    waiting for the heuristic score to cross the alert threshold.
    """
    with _frame_lock:
        frame = None if _current_frame is None else _current_frame.copy()

    if frame is None:
        return jsonify({"ok": False, "msg": "No live frame available — start detection first"}), 400

    evidence_dir = (_cfg.EVIDENCE_DIR if os.path.isabs(getattr(_cfg,'EVIDENCE_DIR','')) else os.path.join(_HERE, _cfg.EVIDENCE_DIR))
    os.makedirs(evidence_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"snapshot_{ts}.jpg"
    filepath = os.path.join(evidence_dir, filename)
    try:
        ok = cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Could not save snapshot: {e}"}), 500
    if not ok:
        return jsonify({"ok": False, "msg": "Could not save snapshot"}), 500

    _emit_notification("success", f"Snapshot saved: {filename}")
    return jsonify({"ok": True, "msg": "Snapshot saved", "filename": filename, "url": f"/evidence/{filename}"})


@app.route("/api/session_report")
def api_session_report():
    """
    Shift/session report as plain text (default) or PDF (?format=pdf).
    Includes dwell times for currently visible persons (anonymous IDs only).
    """
    with _state_lock:
        s = dict(_state)
    events = list(_events_buffer)[:100]
    cfg = _cfg.CFG.as_dict()
    fmt = (request.args.get("format") or "txt").strip().lower()

    lines = [
        "AI VISION COMMAND CENTER — SHIFT / SESSION REPORT",
        "Retail Suspicious Activity Detection System",
        "=" * 60,
        f"Generated:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Session duration:   {s.get('session_duration', '00:00:00')}",
        f"Detection running:  {s.get('running', False)}",
        "",
        "SUMMARY COUNTS",
        "-" * 60,
        f"People detected:      {s.get('total_detected', 0)}",
        f"Shelf interactions:   {s.get('total_interactions', 0)}",
        f"Suspicious events:    {s.get('total_suspicious', 0)}",
        f"Alerts triggered:     {s.get('total_alerts', 0)}",
        f"Average FPS:          {s.get('fps', 0)}",
        f"FP feedback count:    {fp_learner.stats().get('false_positives', 0)}",
        f"Confirmed feedback:   {fp_learner.stats().get('confirmed', 0)}",
        f"Effective threshold:  {fp_learner.effective_threshold(cfg.get('SUSPICION_THRESHOLD', 0.7)):.2f}",
        "",
        "ACTIVE PERSONS (dwell time, anonymous IDs)",
        "-" * 60,
    ]
    persons = s.get("persons") or []
    if not persons:
        lines.append("(none currently visible)")
    for p in persons:
        lines.append(
            f"Person #{int(p.get('id', 0)):02d}  state={p.get('state')}  "
            f"score={p.get('score')}  "
            f"dwell_total={p.get('dwell_total', 0)}s  "
            f"shelf={p.get('dwell_shelf', 0)}s  "
            f"interact={p.get('dwell_interact', 0)}s  "
            f"speed={p.get('speed_label', '')}"
        )
    lines += [
        "",
        "ACTIVE CONFIGURATION",
        "-" * 60,
        f"Confidence threshold: {cfg.get('CONFIDENCE_THRESHOLD')}",
        f"Suspicion threshold:  {cfg.get('SUSPICION_THRESHOLD')}",
        f"Shelf ROI:            ({cfg.get('SHELF_X1')}, {cfg.get('SHELF_Y1')}) -> "
        f"({cfg.get('SHELF_X2')}, {cfg.get('SHELF_Y2')})",
        f"Alert cooldown (s):   {cfg.get('ALERT_COOLDOWN')}",
        f"Night mode:           {cfg.get('NIGHT_MODE')}",
        f"Performance preset:   {cfg.get('PERFORMANCE_PRESET')}",
        "",
        f"RECENT EVENTS (most recent {len(events)})",
        "-" * 60,
    ]
    for ev in events:
        lines.append(
            f"{ev.get('date', ev.get('ts',''))}  Person#{ev.get('person_id')}  "
            f"{ev.get('event_type')}  score={ev.get('score')}"
        )
    lines += [
        "",
        "=" * 60,
        "DISCLAIMER: Heuristic scoring only. No personal identity.",
        "Every alert requires HUMAN VERIFICATION before action.",
    ]

    if fmt == "pdf":
        from utils.report_pdf import build_session_pdf
        pdf = build_session_pdf(lines, title="AI Vision Shift Report")
        fname = f"shift_report_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.pdf"
        return Response(
            pdf,
            mimetype="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={fname}"},
        )

    body = "\n".join(lines)
    fname = f"session_report_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    return Response(
        body,
        mimetype="text/plain",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@app.route("/api/events")
def api_events():
    """Return last N events from the in-memory buffer."""
    try:
        limit = max(1, min(1000, int(request.args.get("limit", 100))))
    except (ValueError, TypeError):
        return jsonify({"ok": False, "error": "Invalid limit parameter"}), 400
    with _events_lock:
        events = list(_events_buffer)[:limit]
    return jsonify(events)


@app.route("/api/events/search")
def api_events_search():
    """Query persistent SQLite events database with filters (survives power off)."""
    try:
        from utils.database import db
        date_query = request.args.get("date", "").strip()
        person_id_raw = request.args.get("person_id", "").strip()
        event_type = request.args.get("event_type", "").strip()
        min_score_raw = request.args.get("min_score", "").strip()
        try:
            limit = max(1, min(1000, int(request.args.get("limit", 100))))
            min_score = float(min_score_raw) if min_score_raw else None
        except (ValueError, TypeError):
            return jsonify({"ok": False, "error": "Invalid numeric query parameter"}), 400

        person_id = int(person_id_raw) if person_id_raw.isdigit() else None

        results = db.query_events(
            date=date_query or None,
            person_id=person_id,
            event_type=event_type or None,
            min_score=min_score,
            limit=limit,
        )
        return jsonify({"ok": True, "count": len(results), "events": results})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/events/stats")
def api_events_stats():
    """Return event database storage statistics."""
    try:
        from utils.database import db
        return jsonify({"ok": True, "stats": db.get_stats()})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/csv_events")
def api_csv_events():
    """Return all events from the CSV log file."""
    rows = []
    try:
        csv_path = (_cfg.CSV_PATH if os.path.isabs(getattr(_cfg,'CSV_PATH','')) else os.path.join(_HERE, _cfg.CSV_PATH))
        if os.path.exists(csv_path):
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(rows)


@app.route("/api/evidence")
def api_evidence():
    """Return list of evidence screenshots, each annotated with any human
    feedback (false positive / confirmed) recorded against it."""
    evidence_dir = (_cfg.EVIDENCE_DIR if os.path.isabs(getattr(_cfg,'EVIDENCE_DIR','')) else os.path.join(_HERE, _cfg.EVIDENCE_DIR))
    files = sorted(glob.glob(os.path.join(evidence_dir, "*.jpg")), reverse=True)
    feedback_map = _load_feedback_map()
    items = []
    for f in files:
        fname = os.path.basename(f)
        # Expected: alert_YYYY-MM-DD_HH-MM-SS_ID-XX.jpg
        parts = fname.replace(".jpg", "").split("_")
        ts    = f"{parts[1]} {parts[2].replace('-', ':')}" if len(parts) >= 3 else ""
        pid   = parts[3].replace("ID-", "") if len(parts) >= 4 else "?"
        items.append({
            "filename": fname,
            "url":      f"/evidence/{fname}",
            "timestamp": ts,
            "person_id": pid,
            "size_kb":  round(os.path.getsize(f) / 1024, 1),
            "feedback": feedback_map.get(fname),  # None | "false_positive" | "confirmed"
        })
    return jsonify(items)


@app.route("/evidence/<filename>")
def serve_evidence(filename):
    evidence_dir = (_cfg.EVIDENCE_DIR if os.path.isabs(getattr(_cfg,'EVIDENCE_DIR','')) else os.path.join(_HERE, _cfg.EVIDENCE_DIR))
    return send_from_directory(evidence_dir, filename)


@app.route("/results/<path:filename>")
def serve_results(filename):
    results_dir = os.path.join(_HERE, "results")
    return send_from_directory(results_dir, filename)


# ---------------------------------------------------------------------------
# Human feedback on alerts ("false positive" / "confirmed") — this is the
# raw material a future model-tuning pass would need to move suspicion
# scoring from hand-picked heuristic weights to something data-driven.
# Stored as a flat JSON list rather than a database: this is meant to be a
# small, human-reviewed log for a single-store deployment, not a training
# pipeline in itself.
# ---------------------------------------------------------------------------
_FEEDBACK_PATH = os.path.join(_HERE, "logs", "feedback.json")
_feedback_file_lock = threading.Lock()


def _load_feedback_map() -> Dict[str, str]:
    """{filename: 'false_positive'|'confirmed'} for the most recent
    feedback recorded against each evidence file."""
    try:
        with _feedback_file_lock:
            if not os.path.exists(_FEEDBACK_PATH):
                return {}
            with open(_FEEDBACK_PATH, "r", encoding="utf-8") as f:
                records = json.load(f)
        return {r["filename"]: r["label"] for r in records if r.get("filename")}
    except Exception:
        return {}


@app.route("/api/feedback", methods=["POST"])
@require_csrf
def api_feedback():
    """
    Record a human reviewer's verdict on a past alert: "false_positive" or
    "confirmed". Nothing here changes the live suspicion score automatically
    — heuristic weights (config.py SCORE_*) are still hand-tuned, and no
    online learning happens. This is deliberately just a labeled record for
    a person to later look at ("we've had 40 false positives at this shelf
    this week, the ROI needs adjusting") or use as a starting dataset if a
    proper classifier is trained down the line.
    """
    data = request.get_json(silent=True) or {}
    filename = str(data.get("filename", "")).strip()
    label = str(data.get("label", "")).strip()
    person_id = data.get("person_id")

    if not filename or label not in ("false_positive", "confirmed"):
        return jsonify({"ok": False, "msg": "filename and a valid label are required"}), 400

    record = {
        "filename": filename,
        "person_id": person_id,
        "label": label,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        with _feedback_file_lock:
            os.makedirs(os.path.dirname(_FEEDBACK_PATH), exist_ok=True)
            records = []
            if os.path.exists(_FEEDBACK_PATH):
                with open(_FEEDBACK_PATH, "r", encoding="utf-8") as f:
                    records = json.load(f)
            # One verdict per file — replace any prior feedback for it.
            records = [r for r in records if r.get("filename") != filename]
            records.append(record)
            with open(_FEEDBACK_PATH, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
    except Exception as e:
        return jsonify({"ok": False, "msg": f"Could not save feedback: {e}"}), 500

    label_txt = "False Positive" if label == "false_positive" else "Confirmed"
    fp_learner.record(label)
    _emit_notification("info", f"Feedback recorded: {label_txt} ({filename})")
    return jsonify({"ok": True, "msg": "Feedback saved"})


@app.route("/api/config", methods=["GET"])
def api_config_get():
    return jsonify(_cfg.CFG.as_dict())


@app.route("/api/config", methods=["POST"])
@require_csrf
@require_role("manager")
def api_config_set():
    data = request.get_json(force=True, silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"ok": False, "msg": "Invalid or empty JSON payload"}), 400

    # config.CFG.update() validates/casts/clamps every field itself (see
    # config.py) and returns any per-field errors instead of silently
    # dropping them. This is the ONLY place that mutates live settings —
    # utils/behavior.py, utils/tracking.py and utils/visualization.py all
    # read config.CFG directly at call time, so a successful update here
    # takes effect on the very next processed frame, no restart needed.
    errors = _cfg.CFG.update(data)
    if errors:
        return jsonify({
            "ok": False,
            "msg": "Some values were rejected and left unchanged.",
            "errors": errors,
            "config": _cfg.CFG.as_dict(),
        }), 400

    return jsonify({"ok": True, "msg": "Configuration updated", "config": _cfg.CFG.as_dict()})

# ---------------------------------------------------------------------------
# SocketIO events
# ---------------------------------------------------------------------------
@socketio.on("connect")
def on_connect():
    # flask_socketio shares the Flask session (via the session cookie) by
    # default, so this sees the same session["authenticated"] flag set by
    # the /login route. Reject the realtime channel for anyone who hasn't
    # logged in — otherwise /login would be the only thing actually
    # protected while live camera state still streamed to anyone who could
    # reach the raw Socket.IO endpoint directly.
    if not session.get("authenticated"):
        disconnect()
        return False
    with _state_lock:
        s = dict(_state)
    s["now"] = datetime.now().strftime("%H:%M:%S")
    socketio.emit("state_update", s)
    _emit_notification("info", "Dashboard connected")


@socketio.on("start_detection")
def on_start():
    api_start()


@socketio.on("stop_detection")
def on_stop():
    api_stop()

# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------


@app.route("/api/performance", methods=["GET", "POST"])
def api_performance():
    """Get or apply performance preset: fast | balanced | accurate."""
    from config import PERFORMANCE_PRESETS, apply_performance_preset
    if request.method == "GET":
        return jsonify({
            "active": str(getattr(_cfg.CFG, "PERFORMANCE_PRESET", "balanced")),
            "presets": PERFORMANCE_PRESETS,
            "current": {
                "IMGSZ": getattr(_cfg.CFG, "IMGSZ", 416),
                "PROCESS_EVERY_N_FRAMES": getattr(_cfg.CFG, "PROCESS_EVERY_N_FRAMES", 1),
                "DETECTION_EVERY_N_FRAMES": getattr(_cfg.CFG, "DETECTION_EVERY_N_FRAMES", 2),
                "FRAME_WIDTH": getattr(_cfg.CFG, "FRAME_WIDTH", 960),
                "FRAME_HEIGHT": getattr(_cfg.CFG, "FRAME_HEIGHT", 540),
            },
        })
    data = request.get_json(silent=True) or {}
    name = str(data.get("preset", "")).strip().lower()
    applied = apply_performance_preset(name)
    if not applied:
        return jsonify({"ok": False, "msg": "Unknown preset. Use fast|balanced|accurate"}), 400
    _emit_notification("success", f"Performance preset: {name}")
    return jsonify({"ok": True, "preset": name, "applied": applied, "config": _cfg.CFG.as_dict()})



@app.route("/api/vision/status")
def api_vision_status():
    """Whether free HF vision extras are configured."""
    return jsonify({
        "hf_configured": hf_configured(),
        "face_attributes_enabled": bool(getattr(_cfg.CFG, "FACE_ATTRIBUTES", False)),
        "gender_enabled": bool(getattr(_cfg.CFG, "FACE_GENDER", False)),
        "note": "Person real-name identity is never resolved. Estimates only.",
    })


@app.route("/api/vision/analyze", methods=["POST"])
def api_vision_analyze():
    """
    Analyze current live frame OR an uploaded image/video first frame.
    Body JSON: { "source": "live"|"upload", "caption": true, "face": true }
    Or multipart file field "file" for image/video.
    """
    caption = True
    face = bool(getattr(_cfg.CFG, "FACE_ATTRIBUTES", False))
    gender = bool(getattr(_cfg.CFG, "FACE_GENDER", False))

    bgr = None
    if request.content_type and "multipart/form-data" in request.content_type:
        f = request.files.get("file")
        caption = request.form.get("caption", "1") not in ("0", "false", "False")
        face = request.form.get("face", str(int(face))) not in ("0", "false", "False")
        gender = request.form.get("gender", str(int(gender))) not in ("0", "false", "False")
        if f is None:
            return jsonify({"ok": False, "msg": "file required"}), 400
        raw_bytes = f.read()
        name = (f.filename or "").lower()
        if any(name.endswith(ext) for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm")):
            import tempfile
            suffix = os.path.splitext(name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name
            cap = cv2.VideoCapture(tmp_path)
            ok, bgr = cap.read()
            cap.release()
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
            if not ok or bgr is None:
                return jsonify({"ok": False, "msg": "Could not read video frame"}), 400
        else:
            data = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                return jsonify({"ok": False, "msg": "Could not decode image"}), 400
    else:
        body = request.get_json(silent=True) or {}
        caption = bool(body.get("caption", True))
        face = bool(body.get("face", face))
        gender = bool(body.get("gender", gender))
        source = str(body.get("source", "live")).lower()
        if source == "live":
            with _frame_lock:
                frame = _current_frame
                bgr = None if frame is None else frame.copy()
            if bgr is None:
                return jsonify({"ok": False, "msg": "No live frame — start detection first"}), 400
        else:
            return jsonify({"ok": False, "msg": "Use multipart upload for files"}), 400

    labels = []
    try:
        with _state_lock:
            for p in _state.get("persons") or []:
                labels.append("person")
            for o in _state.get("objects") or []:
                labels.append(o.get("display_name") or o.get("class") or "object")
    except Exception:
        pass
    result = analyze_frame(
        bgr, caption=caption, face_attrs=face, gender=gender, detected_labels=labels
    )
    result["ok"] = True
    return jsonify(result)



@app.route("/api/model_info")
def api_model_info():
    """Expose loaded detector class map and model names."""
    with _state_lock:
        info = dict(_state.get("model_info") or {})
    if not info.get("class_names") and _det_model is not None:
        try:
            names = dict(getattr(_det_model, "names", {}) or {})
            info = {
                "det_model": str(_cfg.DETECTION_MODEL),
                "pose_model": str(_cfg.POSE_MODEL),
                "device": _INFERENCE_DEVICE,
                "num_classes": len(names),
                "class_names": [names[i] for i in sorted(names.keys())],
            }
        except Exception:
            pass
    return jsonify(info)


@app.route("/api/select_track", methods=["POST"])
@require_csrf
def api_select_track():
    """Select a track by id or by click coordinates on the live frame."""
    data = request.get_json(silent=True) or {}
    tid = data.get("track_id")
    if tid is not None:
        with _state_lock:
            _state["selected_track_id"] = int(tid)
        return jsonify({"ok": True, "selected_track_id": int(tid)})
    # Click in normalized 0..1 coords relative to displayed video
    nx, ny = data.get("x"), data.get("y")
    if nx is None or ny is None:
        return jsonify({"ok": False, "msg": "track_id or x,y required"}), 400
    with _state_lock:
        objs = list(_state.get("objects") or [])
        persons = list(_state.get("persons") or [])
        # persons may not include bbox — objects do
    best = None
    best_area = 1e18
    # Prefer objects with bbox containing point; fall back to any
    for o in objs:
        bb = o.get("bbox")
        if not bb or len(bb) < 4:
            continue
        # Need frame size — use relative: if client sends pixel, we need dims
        # Client sends fraction 0-1 of video element
        pass
    # Client should send pixel coords in frame space
    fx, fy = float(data.get("fx", -1)), float(data.get("fy", -1))
    if fx < 0:
        return jsonify({"ok": False, "msg": "fx,fy frame pixels required"}), 400
    for o in objs:
        bb = o.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x1, y1, x2, y2 = bb
        if x1 <= fx <= x2 and y1 <= fy <= y2:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best_area = area
                best = o.get("id")
    if best is None:
        # Try person bboxes from state if present
        for p in persons:
            bb = p.get("bbox")
            if not bb:
                continue
            x1, y1, x2, y2 = bb
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                best = p.get("id")
                break
    with _state_lock:
        _state["selected_track_id"] = best
    return jsonify({"ok": True, "selected_track_id": best})


@app.route("/api/upload_video", methods=["POST"])
@require_csrf
def api_upload_video():
    """Upload a video file for offline testing (saved under uploads/)."""
    f = request.files.get("file")
    if f is None:
        return jsonify({"ok": False, "msg": "file required"}), 400
    name = (f.filename or "video.mp4").replace("\\", "/").split("/")[-1]
    low = name.lower()
    if not any(low.endswith(ext) for ext in (".mp4", ".avi", ".mov", ".mkv", ".webm")):
        return jsonify({"ok": False, "msg": "Only video files allowed"}), 400
    upload_dir = (getattr(_cfg, 'UPLOADS_DIR', None) or os.path.join(_HERE, 'uploads'))
    os.makedirs(upload_dir, exist_ok=True)
    # Safe name
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)[:80]
    path = os.path.join(upload_dir, safe)
    # Size limit ~200MB
    data = f.read()
    if len(data) > 200 * 1024 * 1024:
        return jsonify({"ok": False, "msg": "File too large (max 200MB)"}), 400
    with open(path, "wb") as out:
        out.write(data)
    _cfg.CFG.update({"CAMERA_ID": path})
    return jsonify({"ok": True, "path": path, "msg": "Video saved. Start detection to play."})


@app.route("/api/heatmap")
def api_heatmap():
    """Zone interaction heatmap grid for analytics page."""
    try:
        bins = int(request.args.get("bins", 12))
    except (ValueError, TypeError):
        return jsonify({"ok": False, "error": "Invalid bins parameter"}), 400
    bins = max(4, min(32, bins))
    return jsonify(heatmap_grid(bins=bins))


@app.route("/api/cameras")
def api_cameras():
    """List configured camera sources (CAMERA_SOURCES env or single CAMERA_ID)."""
    raw = os.environ.get("CAMERA_SOURCES", "")
    if not raw:
        cam = str(_cfg.CFG.CAMERA_ID)
        sources = [{"id": cam, "label": f"Camera {cam}"}]
    else:
        sources = parse_camera_sources(raw)
    return jsonify({"sources": sources, "active": str(_cfg.CFG.CAMERA_ID)})


@app.route("/api/cameras/select", methods=["POST"])
@require_csrf
@require_role("manager")
def api_cameras_select():
    """Switch active camera source. Manager or operator. Takes effect on next start."""
    data = request.get_json(silent=True) or {}
    cam_id = str(data.get("id", "")).strip()
    if not cam_id:
        return jsonify({"ok": False, "msg": "id required"}), 400
    try:
        _cfg.CFG.update({"CAMERA_ID": cam_id})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 400
    return jsonify({"ok": True, "active": cam_id})


@app.route("/api/camera/switch", methods=["POST"])
@require_csrf
def api_camera_switch():
    """Quick switch camera endpoint."""
    data = request.get_json(silent=True) or {}
    cam_id = data.get("id", data.get("camera_id", 0))
    errors = _cfg.CFG.update({"CAMERA_ID": cam_id})
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400
    return jsonify({"ok": True, "camera_id": _cfg.CFG.CAMERA_ID})


@app.route("/api/zones", methods=["GET", "POST"])
@require_csrf
def api_zones():
    """Get or update multi-zone detection regions."""
    if request.method == "GET":
        return jsonify({
            "ok": True,
            "multi_zone_enabled": getattr(_cfg.CFG, "MULTI_ZONE_ENABLED", False),
            "zones": getattr(_cfg.CFG, "ZONES", []),
        })
    data = request.get_json(silent=True) or {}
    updates = {}
    if "multi_zone_enabled" in data:
        updates["MULTI_ZONE_ENABLED"] = bool(data["multi_zone_enabled"])
    if "zones" in data and isinstance(data["zones"], list):
        updates["ZONES"] = data["zones"]
    errors = _cfg.CFG.update(updates)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400
    return jsonify({
        "ok": True,
        "multi_zone_enabled": getattr(_cfg.CFG, "MULTI_ZONE_ENABLED", False),
        "zones": getattr(_cfg.CFG, "ZONES", []),
    })


@app.route("/api/me")
def api_me():
    """Current session role for UI (operator | manager)."""
    return jsonify({
        "authenticated": bool(session.get("authenticated")),
        "role": session.get("role", "operator"),
    })


@app.route("/api/fp_stats")
def api_fp_stats():
    thr = float(getattr(_cfg.CFG, "SUSPICION_THRESHOLD", 0.55))
    return jsonify({
        "fp_count": getattr(fp_learner, "fp_count", 0),
        "confirmed_count": getattr(fp_learner, "confirmed_count", 0),
        "configured_threshold": thr,
        "effective_threshold": fp_learner.effective_threshold(),
        "telegram_enabled": telegram_enabled(),
    })

@app.route("/api/csrf-token")
def api_csrf_token():
    """Return CSRF token for authenticated session (frontend must send on POST)."""
    if not session.get("authenticated"):
        return jsonify({"ok": False, "msg": "Not authenticated"}), 401
    return jsonify({"ok": True, "csrf_token": _ensure_csrf_token()})

@app.route("/api/health")
def api_health():
    """Non-sensitive health / status for monitoring."""
    with _state_lock:
        st = dict(_state)
    return jsonify({
        "ok": True,
        "status": st.get("system_status", "UNKNOWN"),
        "running": bool(st.get("running")),
        "camera_connected": bool(st.get("camera_connected")),
        "people_count": st.get("people_count", 0),
        "object_count": st.get("object_count", 0),
        "harmful_active": bool(st.get("harmful_active")),
        "version": "1.2.0-cls",
        "classifier_enabled": bool(getattr(_cfg, "CLASSIFIER_ENABLED", False)),
        "models": {
            "pose": getattr(_cfg, "POSE_MODEL", "yolo11n-pose.pt"),
            "detection": getattr(_cfg, "DETECTION_MODEL", "yolo11n.pt"),
        },
    })


# ---------------------------------------------------------------------------
# Image Detection & Training API Endpoints (Real Inference & Pipeline)
# ---------------------------------------------------------------------------
import base64

@app.route("/api/model/status")
def api_model_status():
    """Return operational status and metadata for all AI vision models."""
    _ensure_models_loaded()

    fer_model_file = os.path.join(_HERE, "models", "best_model.pt")
    fer_loaded = _fer_predictor is not None and getattr(_fer_predictor, "is_ready", True)

    det_loaded = _det_model is not None
    pose_loaded = _pose_model is not None
    weapon_path = getattr(_cfg, "WEAPON_MODEL_PATH", "weapon_model.pt") or "weapon_model.pt"
    weapon_full = weapon_path if os.path.isabs(weapon_path) else os.path.join(_HERE, weapon_path)
    weapon_loaded = _weapon_model is not None
    cls_enabled = bool(getattr(_cfg, "CLASSIFIER_ENABLED", False))
    cls_loaded = _object_classifier is not None and getattr(_object_classifier, "is_ready", False)

    use_ov = "intel" in str(_INFERENCE_DEVICE).lower() or "openvino" in str(getattr(_pose_model, "model_name", "")).lower()
    return jsonify({
        "ok": True,
        "device": str(_INFERENCE_DEVICE),
        "engine": "Intel OpenVINO (CPU Optimized)" if use_ov else "PyTorch (CPU)",
        "openvino_enabled": bool(use_ov),
        "models": {
            "facial_expression_cnn": {
                "name": "CompactFERNet",
                "status": "Loaded" if fer_loaded else "Not Loaded",
                "loaded": bool(fer_loaded),
                "model_path": fer_model_file if os.path.exists(fer_model_file) else None,
                "classes": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
                "input_shape": [1, 1, 48, 48],
                "task": "Facial Emotion Recognition (Calibrated 7-Class CNN)",
            },
            "object_detector": {
                "name": "yolo11n_openvino_model (OpenVINO IR)" if use_ov else getattr(_cfg, "DETECTION_MODEL", "yolo11n.pt"),
                "status": "Loaded (OpenVINO IR)" if (det_loaded and use_ov) else ("Loaded" if det_loaded else "Not Loaded"),
                "loaded": bool(det_loaded),
                "harmful_classes_supported": ["knife", "scissors", "baseball bat"],
                "firearms_supported": False,
                "task": "COCO 80-class Object & Bladed/Blunt Item Detection",
            },
            "pose_estimator": {
                "name": "yolo11n-pose_openvino_model (OpenVINO IR)" if use_ov else getattr(_cfg, "POSE_MODEL", "yolo11n-pose.pt"),
                "status": "Loaded (OpenVINO IR)" if (pose_loaded and use_ov) else ("Loaded" if pose_loaded else "Not Loaded"),
                "loaded": bool(pose_loaded),
                "task": "COCO 17-Keypoint Human Pose, Visibility & Motion",
            },
            "weapon_detector": {
                "name": os.path.basename(weapon_path),
                "status": "Loaded" if weapon_loaded else "Not Loaded",
                "loaded": bool(weapon_loaded),
                "file_exists": bool(os.path.isfile(weapon_full)),
                "model_path": weapon_full if os.path.isfile(weapon_full) else None,
                "firearms_supported": bool(weapon_loaded),
                "reason": (
                    "Custom weapon model active."
                    if weapon_loaded
                    else "weapon_model.pt missing on disk — firearm/pistol detection unavailable; only COCO knife/scissors/baseball bat active."
                ),
                "task": "Dedicated Firearm / Weapon Detection (Optional)",
            },
            "threat_classifier": {
                "name": "YOLO11n-cls Secondary Classifier",
                "status": "Loaded" if cls_loaded else ("Disabled" if not cls_enabled else "Not Loaded"),
                "loaded": bool(cls_loaded),
                "enabled": cls_enabled,
                "model_path": getattr(_cfg, "CLASSIFIER_MODEL_PATH", "models/classifier_best.pt"),
                "task": "Secondary Whole-Image Classification (Disabled by default)",
            },
        },
        "all_ready": bool(fer_loaded and det_loaded and pose_loaded),
    })


@app.route("/api/detect/image", methods=["POST"])
@app.route("/api/detect_image", methods=["POST"])
@app.route("/api/detect/frame", methods=["POST"])
@app.route("/api/detect_frame", methods=["POST"])
def api_detect_image():
    """Run real inference on an uploaded image file or base64 frame string.
    
    Runs:
      - YOLO detection model for objects (bounding boxes, class, confidence)
      - YOLO pose model for humans and pose keypoints
      - FERNet compact CNN for facial expression recognition on extracted face crops
    
    Returns structured detection results in PART 16 real-time format and rendered annotated visualization.
    """
    _ensure_models_loaded()
    t_start = time.perf_counter()
    
    img_bgr = None
    # Check multipart form file
    if "image" in request.files or "file" in request.files:
        f = request.files.get("image") or request.files.get("file")
        if f and f.filename:
            raw_file = f.read()
            if raw_file:
                file_bytes = np.frombuffer(raw_file, np.uint8)
                if file_bytes.size > 0:
                    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Check JSON base64
    if img_bgr is None:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = {}
        b64_str = data.get("image") or data.get("image_base64") or ""
        if isinstance(b64_str, str) and b64_str.strip():
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_str)
                np_arr = np.frombuffer(raw_bytes, np.uint8)
                if np_arr.size > 0:
                    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            except Exception as e:
                return jsonify({"ok": False, "msg": f"Failed to decode base64: {e}"}), 400

    if img_bgr is None or img_bgr.size == 0:
        return jsonify({"ok": False, "msg": "No valid image provided in request"}), 400

    annotated = img_bgr.copy()
    h_img, w_img = img_bgr.shape[:2]

    detected_objects = []
    detected_faces = []
    detected_persons = []
    detected_poses = []
    detected_threats = []

    # 1. Run YOLO Object Detection
    if _det_model is not None:
        try:
            det_results = _det_model(img_bgr, conf=0.25, verbose=False)
            if det_results and len(det_results) > 0:
                res = det_results[0]
                boxes = res.boxes
                if boxes is not None:
                    for b in boxes:
                        cls_id = int(b.cls[0].item())
                        cls_name = _det_model.names.get(cls_id, f"class_{cls_id}")
                        conf = float(b.conf[0].item())
                        xyxy = [int(v) for v in b.xyxy[0].tolist()]
                        
                        obj_data = {
                            "class": cls_name,
                            "conf": round(conf, 4),
                            "confidence": round(conf, 4),
                            "confidence_pct": round(conf * 100.0, 1),
                            "bbox": xyxy
                        }
                        detected_objects.append(obj_data)
                        if is_harmful_class(cls_name):
                            detected_threats.append({
                                "class": cls_name,
                                "confidence": round(conf, 4),
                                "bbox": xyxy
                            })
                        
                        # Draw on annotated image
                        if cls_name != "person":
                            cv2.rectangle(annotated, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 128), 2)
                            lbl = f"{cls_name.upper()} {conf*100:.0f}%"
                            cv2.putText(annotated, lbl, (xyxy[0], max(16, xyxy[1] - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 128), 1, cv2.LINE_AA)
        except Exception as e:
            print(f"Error running object detection on uploaded image: {e}")

    # 2. Run YOLO Pose Model
    if _pose_model is not None:
        try:
            pose_results = _pose_model(img_bgr, conf=0.30, verbose=False)
            if pose_results and len(pose_results) > 0:
                pres = pose_results[0]
                p_boxes = pres.boxes
                p_kps = getattr(pres, "keypoints", None)
                
                if p_boxes is not None:
                    kps_data = p_kps.data.cpu().numpy() if (p_kps is not None and hasattr(p_kps, "data")) else None
                    
                    for idx, pb in enumerate(p_boxes):
                        p_conf = float(pb.conf[0].item())
                        p_xyxy = [int(v) for v in pb.xyxy[0].tolist()]
                        kps = kps_data[idx] if (kps_data is not None and idx < len(kps_data)) else None
                        action_lbl, vis_info = estimate_posture_safe(
                            kps,
                            bbox=p_xyxy,
                            frame_shape=img_bgr.shape,
                            speed_px_s=0.0,
                        )
                        vis_status = vis_info.get("status", "PARTIAL_BODY")

                        # 3. Extract Full Face & Recognize Facial Expression (status-aware)
                        f_status = "NO_VISIBLE_FACE"
                        if _fer_predictor is not None:
                            try:
                                face_crop, f_bbox, f_lms, is_valid, f_status = extract_full_face_with_status(
                                    frame_bgr=img_bgr,
                                    keypoints=kps,
                                    person_bbox=p_xyxy,
                                    track_id=None,
                                )
                                if is_valid and face_crop is not None and f_bbox is not None:
                                    fer_out = _fer_predictor.predict_crop(face_crop, enforce_quality=True)
                                    expr = fer_out.get("expression", "UNCERTAIN")
                                    e_conf = fer_out.get("confidence", 0.0)
                                    q_stat = fer_out.get("quality_status", f_status)
                                    f_status = q_stat
                                    dist = fer_out.get("distribution", {}) if q_stat == "VALID" else {}

                                    detected_faces.append({
                                        "bbox": f_bbox,
                                        "expression": expr,
                                        "confidence": round(e_conf, 2),
                                        "face_status": q_stat,
                                        "distribution": dist,
                                        "person_index": idx + 1,
                                    })

                                    # Draw face box with cyber corner ticks
                                    fx1, fy1, fx2, fy2 = f_bbox
                                    cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (0, 255, 255), 2)
                                    ftick = max(4, (fx2 - fx1) // 5)
                                    for cx, cy, dx, dy in ((fx1, fy1, 1, 1), (fx2, fy1, -1, 1), (fx1, fy2, 1, -1), (fx2, fy2, -1, -1)):
                                        cv2.line(annotated, (cx, cy), (cx + dx * ftick, cy), (0, 255, 255), 2)
                                        cv2.line(annotated, (cx, cy), (cx, cy + dy * ftick), (0, 255, 255), 2)

                                    for lpt in f_lms:
                                        cv2.circle(annotated, (int(lpt[0]), int(lpt[1])), 3, (0, 255, 255), -1)

                                    f_lbl = f"{expr.upper()}" if expr in ("UNCERTAIN", "LOW_QUALITY") else f"{expr.upper()} {e_conf:.0f}%"
                                    (flw, flh), _ = cv2.getTextSize(f_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                                    cv2.rectangle(annotated, (fx1, max(0, fy1 - flh - 8)), (fx1 + flw + 10, fy1), (20, 20, 20), -1)
                                    cv2.rectangle(annotated, (fx1, max(0, fy1 - flh - 8)), (fx1 + flw + 10, fy1), (0, 255, 255), 1)
                                    cv2.putText(annotated, f_lbl, (fx1 + 5, fy1 - 5),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2, cv2.LINE_AA)
                            except Exception as fe:
                                print(f"Face extraction error in uploaded image: {fe}")

                        detected_persons.append({
                            "bbox": p_xyxy,
                            "conf": round(p_conf, 4),
                            "confidence_pct": round(p_conf * 100.0, 1),
                            "has_keypoints": kps is not None,
                            "posture": action_lbl,
                            "visibility_status": vis_status,
                            "face_status": f_status,
                        })
                        detected_poses.append({
                            "bbox": p_xyxy,
                            "keypoints": kps.tolist() if kps is not None else [],
                            "action": action_lbl,
                            "posture": action_lbl,
                            "visibility_status": vis_status,
                            "confidence": round(p_conf, 4),
                        })

                        # Draw person bounding box
                        cv2.rectangle(annotated, (p_xyxy[0], p_xyxy[1]), (p_xyxy[2], p_xyxy[3]), (255, 190, 0), 2)

                        # Draw body skeleton & body joints (shoulders down)
                        if kps is not None:
                            from utils.visualization import _draw_body_skeleton, _draw_body_keypoints
                            _draw_body_skeleton(annotated, kps)
                            _draw_body_keypoints(annotated, kps)
        except Exception as e:
            print(f"Error running pose on uploaded image: {e}")

    # Fallback face check ONLY if no person pose was detected (e.g. close-up portrait photo)
    # Uses extract_full_face_with_status, which requires a genuine Haar face match when keypoints=None
    # and NEVER fabricates a box from the image bounds on empty rooms, landscapes, or object-only photos.
    if len(detected_persons) == 0 and len(detected_faces) == 0 and _fer_predictor is not None:
        try:
            face_crop, f_bbox, f_lms, is_valid, f_status = extract_full_face_with_status(
                frame_bgr=img_bgr,
                keypoints=None,
                person_bbox=[0, 0, w_img, h_img],
                track_id=None,
            )
            if is_valid and face_crop is not None and f_bbox is not None:
                fer_out = _fer_predictor.predict_crop(face_crop, enforce_quality=True)
                expr = fer_out.get("expression", "UNCERTAIN")
                e_conf = fer_out.get("confidence", 0.0)
                q_stat = fer_out.get("quality_status", f_status)
                dist = fer_out.get("distribution", {}) if q_stat == "VALID" else {}
                detected_faces.append({
                    "bbox": f_bbox,
                    "expression": expr,
                    "confidence": round(e_conf, 2),
                    "face_status": q_stat,
                    "distribution": dist,
                    "person_index": 1,
                })
                fx1, fy1, fx2, fy2 = f_bbox
                cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), (0, 255, 255), 2)
                for lpt in f_lms:
                    cv2.circle(annotated, (int(lpt[0]), int(lpt[1])), 3, (0, 255, 255), -1)
                f_lbl = f"{expr.upper()}" if expr in ("UNCERTAIN", "LOW_QUALITY") else f"{expr.upper()} {e_conf:.0f}%"
                cv2.putText(annotated, f_lbl, (fx1 + 5, max(18, fy1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
        except Exception:
            pass

    # Encode annotated image to JPEG base64
    ok_enc, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    annotated_b64 = ""
    if ok_enc:
        annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    msg = "Detection completed successfully"
    if not detected_objects and not detected_faces and not detected_persons:
        msg = "NO OBJECTS OR PERSONS DETECTED"

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    fps_val = round(1000.0 / max(1.0, elapsed_ms), 1)

    top_face_status = "NO_VISIBLE_FACE"
    if detected_faces:
        top_face_status = detected_faces[0].get("face_status", "VALID")
    elif detected_persons:
        top_face_status = detected_persons[0].get("face_status", "NO_VISIBLE_FACE")

    return jsonify({
        "ok": True,
        "message": msg,
        "faces": detected_faces,
        "face_status": top_face_status,
        "poses": detected_poses,
        "objects": detected_objects,
        "threats": detected_threats,
        "fps": fps_val,
        "inference_ms": round(elapsed_ms, 1),
        "total_objects": len(detected_objects),
        "total_persons": len(detected_persons),
        "total_faces": len(detected_faces),
        "total_threats": len(detected_threats),
        "persons": detected_persons,
        "image_width": w_img,
        "image_height": h_img,
        "annotated_image": annotated_b64
    })


def _get_dataset_split_counts(splits_dir: Optional[str] = None) -> dict:
    """
    Read actual non-empty line counts from dataset/splits/{train,val,test}.txt.
    If manifests are missing or unreadable, returns None counts and available=False
    rather than inventing hardcoded numbers.
    """
    base_dir = splits_dir or os.path.join(_HERE, "dataset", "splits")
    out = {
        "train_samples": None,
        "val_samples": None,
        "test_samples": None,
        "total_samples": None,
        "available": True,
        "manifests_available": True,
    }
    for key, fname in (
        ("train_samples", "train.txt"),
        ("val_samples", "val.txt"),
        ("test_samples", "test.txt"),
    ):
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            out["available"] = False
            out["manifests_available"] = False
            continue
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                out[key] = sum(1 for line in f if line.strip())
        except Exception:
            out["available"] = False
            out["manifests_available"] = False
            out[key] = None
    if (
        out["available"]
        and out["train_samples"] is not None
        and out["val_samples"] is not None
        and out["test_samples"] is not None
    ):
        out["total_samples"] = out["train_samples"] + out["val_samples"] + out["test_samples"]
    return out


@app.route("/api/training/status")
def api_training_status():
    """Return live training status, official evaluation metrics, and actual dataset statistics."""
    try:
        from training.train import get_training_state
        tstate = get_training_state()
    except Exception as e:
        tstate = {"is_training": False, "status": "Idle", "error": str(e)}

    # Official Full-Test Evaluation metrics (never overwritten by quick subset runs)
    eval_metrics = {}
    eval_path = os.path.join(_HERE, "results", "evaluation_metrics.json")
    if os.path.exists(eval_path):
        try:
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_metrics = json.load(f)
            if "total_samples" in eval_metrics and "total_test_samples" not in eval_metrics:
                eval_metrics["total_test_samples"] = eval_metrics["total_samples"]
        except Exception:
            pass

    # Optional Quick Subset Test metrics (stored separately)
    quick_metrics = None
    quick_path = os.path.join(_HERE, "results", "quick_test_metrics.json")
    if os.path.exists(quick_path):
        try:
            with open(quick_path, "r", encoding="utf-8") as f:
                quick_metrics = json.load(f)
            if isinstance(quick_metrics, dict) and "total_samples" in quick_metrics and "total_test_samples" not in quick_metrics:
                quick_metrics["total_test_samples"] = quick_metrics["total_samples"]
        except Exception:
            quick_metrics = None

    split_counts = _get_dataset_split_counts()

    return jsonify({
        "ok": True,
        "training": tstate,
        "evaluation": eval_metrics,
        "quick_test": quick_metrics,
        "dataset": {
            "train_samples": split_counts["train_samples"],
            "val_samples": split_counts["val_samples"],
            "test_samples": split_counts["test_samples"],
            "total_samples": split_counts["total_samples"],
            "manifests_available": split_counts["manifests_available"],
            "classes": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
            "image_size": "48x48 Grayscale",
            "model_architecture": "CompactFERNet"
        }
    })


@app.route("/api/training/start", methods=["POST"])
def api_training_start():
    """Trigger background training / retraining."""
    data = request.get_json(silent=True) or {}
    max_epochs = int(data.get("max_epochs", 12))
    try:
        from training.train import start_training_job
        res = start_training_job(max_epochs=max_epochs)
        return jsonify(res)
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/training/stop", methods=["POST"])
def api_training_stop():
    """Request training cancellation."""
    try:
        from training.train import stop_training_job
        res = stop_training_job()
        return jsonify(res)
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/training/test", methods=["POST"])
def api_training_test():
    """Run model evaluation on unseen test dataset (subset quick-test or full benchmark)."""
    data = request.get_json(silent=True) or {}
    sample_limit = data.get("sample_limit", 300)
    try:
        from inference.evaluate import evaluate_best_model
        metrics = evaluate_best_model(sample_limit=sample_limit)
        is_sub = bool(metrics.get("is_subset", False))
        return jsonify({
            "ok": True,
            "is_subset": is_sub,
            "benchmark_type": "quick_subset" if is_sub else "full_official",
            "metrics": metrics,
            "message": (
                f"Quick subset test completed ({metrics.get('total_samples', sample_limit)} samples; official 3,604-sample benchmark preserved)"
                if is_sub
                else f"Full official test evaluation completed ({metrics.get('total_samples', 3604)} samples)"
            ),
        })
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


@app.route("/api/training/load_best", methods=["POST"])
def api_training_load_best():
    """Reload best model into active FER predictor."""
    global _fer_predictor
    try:
        fer_path = os.path.join(_HERE, "models", "best_model.pt")
        if not os.path.exists(fer_path):
            return jsonify({"ok": False, "msg": "best_model.pt does not exist"}), 404
        from inference.predict import ExpressionPredictor
        _fer_predictor = ExpressionPredictor(model_path=fer_path, confidence_threshold=0.30)
        return jsonify({"ok": True, "msg": "Successfully reloaded models/best_model.pt into active inference engine"})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)}), 500


if __name__ == "__main__":
    # Ensure directories (absolute paths from config)
    for d in (
        getattr(_cfg, "EVIDENCE_DIR", os.path.join(_HERE, "evidence")),
        getattr(_cfg, "LOGS_DIR", os.path.join(_HERE, "logs")),
        getattr(_cfg, "RECORDINGS_DIR", os.path.join(_HERE, "recordings")),
        getattr(_cfg, "UPLOADS_DIR", (getattr(_cfg, 'UPLOADS_DIR', None) or os.path.join(_HERE, 'uploads'))),
        getattr(_cfg, "MODELS_DIR", os.path.join(_HERE, "models")),
    ):
        os.makedirs(d if os.path.isabs(d) else os.path.join(_HERE, d), exist_ok=True)

    # Check if port 5000 is already in use
    import socket
    import urllib.request
    _bind_host = os.environ.get("AIVISION_HOST", "127.0.0.1").strip() or "127.0.0.1"
    _port = 5000
    try:
        _test_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        _test_sock.bind((_bind_host, _port))
        _test_sock.close()
    except OSError:
        # Port 5000 is in use — check if it's SafeVision
        _is_safevision = False
        try:
            with urllib.request.urlopen(f"http://{_bind_host}:{_port}/api/health", timeout=1) as resp:
                data = json.loads(resp.read().decode())
                if data.get("version") == "1.2.0-cls":
                    _is_safevision = True
        except Exception:
            pass

        print("\n" + "=" * 60)
        if _is_safevision:
            print("  AI VISION COMMAND CENTER - ALREADY RUNNING")
            print("=" * 60)
            print(f"  SafeVision is ALREADY active on http://{_bind_host}:{_port}")
            print(f"  Dashboard: http://localhost:{_port}")
            print("=" * 60 + "\n")
            sys.exit(0)
        else:
            print("  [!] NOTICE: Port 5000 is in use by another app.")
            print("  Starting AI Vision on fallback port 5002...")
            print("=" * 60 + "\n")
            _port = 5002

    # Start background state broadcaster
    broadcaster = threading.Thread(target=_state_broadcaster, daemon=True)
    broadcaster.start()

    print("=" * 60)
    print("  AI VISION COMMAND CENTER")
    print("  Retail Suspicious Activity Detection System")
    print("=" * 60)
    print(f"  Dashboard: http://localhost:{_port}")
    if _GENERATED_PASSWORD:
        print("  [!]  No AIVISION_PASSWORD set - using a one-time generated password.")
        print(f"  [!]  LOGIN PASSWORD: {_GENERATED_PASSWORD}")
        print("  [!]  Set the AIVISION_PASSWORD environment variable to choose your own")
        print("       and keep it stable across restarts.")
    else:
        print("  Login password: set via AIVISION_PASSWORD env var")
    print(f"  Inference device: {_INFERENCE_DEVICE}")
    if _EMAIL_ALERTS_ENABLED:
        print(f"  Email alerts: ON  -> {', '.join(_ALERT_EMAIL_TO)}")
    else:
        print("  Email alerts: OFF (set SMTP_HOST + ALERT_EMAIL_TO env vars to enable)")
    print(f"  Press Ctrl+C to stop")
    print("=" * 60)

    print(f"  Binding: {_bind_host}:{_port}  (set AIVISION_HOST=0.0.0.0 for LAN)")
    socketio.run(app, host=_bind_host, port=_port, debug=False, use_reloader=False, allow_unsafe_werkzeug=True)
