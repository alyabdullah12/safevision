"""
main.py — Real-Time Retail Suspicious Activity Detection System

Entry point.  Run with:
    python main.py

Keyboard:
    Q  — quit cleanly
    D  — toggle debug overlay
    R  — reset all tracking

⚠  DISCLAIMER
This system detects POTENTIALLY SUSPICIOUS ACTIVITY based on observable
behavior heuristics only.  It does NOT identify individuals, does NOT
make criminal accusations, and requires HUMAN VERIFICATION for every alert.
All tracking uses anonymous IDs.  No faces, identities, or demographics
are processed or stored.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Ensure the shoplifting_detection folder is on the Python path when
# this script is run from inside the folder OR from the parent folder.
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# ---------------------------------------------------------------------------
# Config — import first so all submodules can import from it
# ---------------------------------------------------------------------------
from config import (
    ALERT_COOLDOWN,
    CAMERA_ID,
    CONFIDENCE_THRESHOLD,
    DEBUG,
    DETECTION_MODEL,
    EVIDENCE_DIR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HISTORY_LENGTH,
    IOU_THRESHOLD,
    LOGS_DIR,
    POSE_MODEL,
    PROCESS_EVERY_N_FRAMES,
    RECORDINGS_DIR,
    SUSPICION_THRESHOLD,
)

# ---------------------------------------------------------------------------
# Project utilities
# ---------------------------------------------------------------------------
from utils.alerts import AlertManager
from utils.behavior import (
    hand_near_shelf,
    person_near_shelf,
    should_trigger_alert,
    score_label,
    update_person_behavior,
)
from utils.logger import CSVLogger, EVENT_ENTERED_SHELF, EVENT_HAND_NEAR, EVENT_SUSTAINED, EVENT_OBJECT, EVENT_SUSPICIOUS
from utils.pose import get_all_wrists, get_bbox_center
from utils.tracking import (
    TrackingManager,
    STATE_ALERTED,
    STATE_INTERACTION,
    STATE_NEAR_SHELF,
    STATE_SUSPICIOUS,
)
from utils.visualization import (
    DASHBOARD_WIDTH,
    build_dashboard,
    draw_alert_banner,
    draw_debug_overlay,
    draw_objects,
    draw_person,
    draw_shelf_roi,
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _detect_device() -> str:
    """Auto-pick CUDA GPU > Apple MPS > CPU. Mirrors app.py's device logic
    so the CLI and the web dashboard get the same performance behavior."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[DEVICE] CUDA GPU detected: {torch.cuda.get_device_name(0)}")
            return "0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            print("[DEVICE] Apple Silicon MPS detected")
            return "mps"
    except Exception as e:
        print(f"[DEVICE] Detection failed ({e}), falling back to CPU")
    print("[DEVICE] No GPU detected — using CPU")
    return "cpu"


def load_models():
    """
    Load YOLO pose and detection models via Ultralytics.
    Models are downloaded automatically on first run (~6 MB each for nano).
    Raises SystemExit with a friendly message if loading fails.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("\n[MODEL ERROR] ultralytics is not installed.")
        print("  Fix: pip install ultralytics")
        sys.exit(1)

    pose_model = None
    det_model = None

    print(f"[MODEL] Loading pose model: {POSE_MODEL}")
    try:
        pose_model = YOLO(POSE_MODEL)
        print(f"[MODEL] ✓ Pose model loaded.")
    except Exception as e:
        print(f"\n[MODEL LOAD ERROR]")
        print(f"  Model: {POSE_MODEL}")
        print(f"  Error: {e}")
        print(f"  Ultralytics should auto-download this model.")
        print(f"  If offline, download manually from https://docs.ultralytics.com/models/")
        sys.exit(1)

    print(f"[MODEL] Loading detection model: {DETECTION_MODEL}")
    try:
        det_model = YOLO(DETECTION_MODEL)
        print(f"[MODEL] ✓ Detection model loaded.")
    except Exception as e:
        print(f"\n[MODEL LOAD ERROR]")
        print(f"  Model: {DETECTION_MODEL}")
        print(f"  Error: {e}")
        sys.exit(1)

    return pose_model, det_model


# ---------------------------------------------------------------------------
# Camera initialization
# ---------------------------------------------------------------------------

def open_camera(camera_id: int) -> cv2.VideoCapture:
    """
    Open the webcam and set resolution.  Exits with a friendly error if
    the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Try without backend hint
        cap = cv2.VideoCapture(camera_id)

    if not cap.isOpened():
        print("\n[CAMERA ERROR] Unable to open webcam.")
        print("  Possible solutions:")
        print("  1. Check camera connection.")
        print("  2. Close other applications using the camera (e.g., Teams, Zoom).")
        print(f"  3. Try CAMERA_ID = 1 (or another index) in config.py")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)    # reduce latency

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAMERA] ✓ Opened camera {camera_id} at {actual_w}×{actual_h}")
    return cap


# ---------------------------------------------------------------------------
# Object detection helper
# ---------------------------------------------------------------------------

def run_detection(det_model, frame: np.ndarray, device: str = "cpu") -> List[dict]:
    """
    Run YOLO object detection on `frame`.
    Returns a list of dicts: {class, conf, bbox}.
    Skips person detections (class 0) — those are handled by the pose model.
    """
    try:
        results = det_model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
            classes=None,      # detect all classes
            device=device,
        )
        objects = []
        if results and len(results) > 0:
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    if cls_id == 0:     # skip 'person' class
                        continue
                    cls_name = det_model.names.get(cls_id, str(cls_id))
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    objects.append({"class": cls_name, "conf": conf, "bbox": xyxy})
        return objects
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Pose inference helper
# ---------------------------------------------------------------------------

def run_pose(pose_model, frame: np.ndarray, device: str = "cpu"):
    """
    Run YOLO pose estimation on `frame`.
    Returns the results object or None on failure.
    """
    try:
        results = pose_model.track(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            persist=True,           # maintain tracking IDs across frames
            verbose=False,
            device=device,
        )
        return results
    except Exception as e:
        print(f"[POSE] Warning: inference failed — {e}")
        return None


# ---------------------------------------------------------------------------
# Parse pose results
# ---------------------------------------------------------------------------

def parse_pose_results(results) -> List[dict]:
    """
    Parse Ultralytics pose results into a list of person dicts:
        {track_id, bbox, conf, keypoints}
    """
    persons = []
    if results is None:
        return persons

    try:
        r = results[0]
    except (TypeError, IndexError):
        return persons

    if r is None or r.boxes is None or len(r.boxes) == 0:
        return persons

    boxes = r.boxes
    keypoints_data = r.keypoints if hasattr(r, "keypoints") and r.keypoints is not None else None

    for i, box in enumerate(boxes):
        try:
            cls_id = int(box.cls[0].item()) if box.cls is not None else -1
            if cls_id != 0:     # only persons (COCO class 0)
                continue

            conf = float(box.conf[0].item()) if box.conf is not None else 0.0
            if conf < CONFIDENCE_THRESHOLD:
                continue

            xyxy = box.xyxy[0].tolist()

            # Tracking ID — use only real IDs, skip if unavailable
            if box.id is not None:
                track_id = int(box.id[0].item())
            else:
                # No tracker ID yet (happens on very first frame) — skip
                continue

            # Keypoints
            kp = None
            if keypoints_data is not None:
                try:
                    kp_tensor = keypoints_data.data[i]   # shape (17, 3)
                    kp = kp_tensor.cpu().numpy()
                except (IndexError, AttributeError):
                    pass

            persons.append({
                "track_id": track_id,
                "bbox": xyxy,
                "conf": conf,
                "keypoints": kp,
            })
        except (AttributeError, IndexError, TypeError):
            continue

    return persons


# ---------------------------------------------------------------------------
# Session statistics tracker
# ---------------------------------------------------------------------------

class SessionStats:
    def __init__(self):
        self.start_time = time.time()
        self.total_detected: int = 0
        self.total_interactions: int = 0
        self.total_suspicious: int = 0
        self.total_alerts: int = 0
        self._seen_ids: set = set()
        self._interacted_ids: set = set()
        self._suspicious_ids: set = set()

    def update(self, persons: List) -> None:
        for p in persons:
            if p.track_id not in self._seen_ids:
                self._seen_ids.add(p.track_id)
                self.total_detected += 1
            if p.state in (STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED):
                if p.track_id not in self._interacted_ids:
                    self._interacted_ids.add(p.track_id)
                    self.total_interactions += 1
            if p.state in (STATE_SUSPICIOUS, STATE_ALERTED):
                if p.track_id not in self._suspicious_ids:
                    self._suspicious_ids.add(p.track_id)
                    self.total_suspicious += 1


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    # Ensure required directories exist
    for d in (EVIDENCE_DIR, LOGS_DIR, RECORDINGS_DIR, "models"):
        os.makedirs(d, exist_ok=True)

    print("=" * 60)
    print("  RETAIL SUSPICIOUS ACTIVITY DETECTION SYSTEM")
    print("  ⚠  HEURISTIC PROTOTYPE — NOT A CRIMINAL CLASSIFIER")
    print("  All alerts require HUMAN VERIFICATION")
    print("=" * 60)

    # Load models
    pose_model, det_model = load_models()
    device = _detect_device()

    # Open camera
    cap = open_camera(CAMERA_ID)

    # Subsystems
    tracker = TrackingManager()
    alert_mgr = AlertManager()
    logger = CSVLogger()
    stats = SessionStats()

    # Runtime flags
    debug_mode = DEBUG
    frame_count = 0
    fps = 0.0
    inference_ms = 0.0
    fps_window = []
    MAX_FPS_SAMPLES = 30

    # Previous-state tracking (for one-shot CSV events)
    prev_states: Dict[int, str] = {}
    prev_hand_near: Dict[int, bool] = {}
    prev_sustained: Dict[int, bool] = {}
    prev_object: Dict[int, bool] = {}

    print("\n[SYSTEM] Press Q to quit | D to toggle debug | R to reset tracking\n")

    try:
        while True:
            loop_start = time.time()

            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                print("[CAMERA] Warning: Invalid frame received. Retrying…")
                time.sleep(0.05)
                continue

            frame_count += 1

            # ---- Skip frames for performance ----
            # On skipped frames, still display the last rendered frame and
            # poll keyboard so Q / D / R keys remain responsive.
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    print("\n[SYSTEM] Q pressed — shutting down…")
                    break
                continue

            # ---- Copy for display ----
            display_frame = raw_frame.copy()

            # ---- YOLO Inference ----
            t_infer_start = time.time()

            pose_results = run_pose(pose_model, raw_frame, device=device)
            parsed_persons = parse_pose_results(pose_results)
            detected_objects = run_detection(det_model, raw_frame, device=device)

            inference_ms = (time.time() - t_infer_start) * 1000

            # ---- Update tracking records ----
            active_ids = set()
            for pd in parsed_persons:
                tid = pd["track_id"]
                active_ids.add(tid)
                person = tracker.get_or_create(tid)

                person.bbox = pd["bbox"]
                person.confidence = pd["conf"]
                person.keypoints = pd["keypoints"]

                center = get_bbox_center(pd["bbox"])
                lw, rw = get_all_wrists(pd["keypoints"])

                # Pass the raw detected-object list so behavior.py can do a
                # real wrist-to-object distance association instead of the
                # old "any object overlaps the person's whole bbox" proxy.
                update_person_behavior(person, center, lw, rw, detected_objects)

            # ---- Remove stale tracks ----
            removed = tracker.remove_stale()

            # ---- Session stats update ----
            all_persons = tracker.all_persons()
            stats.update(all_persons)

            # ---- Per-person event logging (one-shot on state change) ----
            for person in all_persons:
                tid = person.track_id

                # Entered shelf zone
                old_state = prev_states.get(tid, "")
                if person.near_shelf and old_state not in (STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED):
                    logger.log_entered_shelf(tid, person.suspicion_score)

                # Hand near shelf (one-shot)
                if person.hand_near_shelf and not prev_hand_near.get(tid, False):
                    logger.log_hand_near(tid, person.suspicion_score)

                # Sustained interaction (one-shot)
                if person.sustained_interaction and not prev_sustained.get(tid, False):
                    logger.log_sustained(tid, person.suspicion_score)

                # Object interaction (one-shot)
                if person.object_interaction and not prev_object.get(tid, False):
                    logger.log_object_interaction(tid, person.suspicion_score)

                # Suspicious state (one-shot)
                if person.state == STATE_SUSPICIOUS and old_state != STATE_SUSPICIOUS:
                    logger.log_suspicious(tid, person.suspicion_score)

                prev_states[tid] = person.state
                prev_hand_near[tid] = person.hand_near_shelf
                prev_sustained[tid] = person.sustained_interaction
                prev_object[tid] = person.object_interaction

            # ---- Alerts ----
            newly_alerted = []
            for person in all_persons:
                if should_trigger_alert(person):
                    screenshot = alert_mgr.trigger_alert(person, display_frame, logger)
                    stats.total_alerts += 1
                    newly_alerted.append(person)

            # ---- Drawing ----
            draw_shelf_roi(display_frame)
            draw_objects(display_frame, detected_objects)

            for person in all_persons:
                draw_person(display_frame, person)
                if debug_mode:
                    draw_debug_overlay(display_frame, person)

            # Alert banner
            alerted_persons = [p for p in all_persons if p.state == STATE_ALERTED]
            draw_alert_banner(display_frame, alerted_persons)

            # FPS overlay on video
            cv2.putText(
                display_frame,
                f"FPS: {fps:.1f}  INF: {inference_ms:.0f}ms",
                (10, display_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # ---- Dashboard sidebar ----
            dashboard = build_dashboard(
                frame_h=display_frame.shape[0],
                fps=fps,
                inference_ms=inference_ms,
                persons=all_persons,
                total_detected=stats.total_detected,
                total_interactions=stats.total_interactions,
                total_suspicious=stats.total_suspicious,
                total_alerts=stats.total_alerts,
                session_start=stats.start_time,
            )

            # Combine video + dashboard
            combined = np.hstack([display_frame, dashboard])
            cv2.imshow("Retail Suspicious Activity Detection — Q to Quit", combined)

            # ---- FPS calculation ----
            loop_elapsed = time.time() - loop_start
            fps_window.append(loop_elapsed)
            if len(fps_window) > MAX_FPS_SAMPLES:
                fps_window.pop(0)
            avg_elapsed = sum(fps_window) / len(fps_window)
            fps = 1.0 / avg_elapsed if avg_elapsed > 0 else 0.0

            # ---- Keyboard input ----
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                print("\n[SYSTEM] Q pressed — shutting down…")
                break
            elif key == ord("d") or key == ord("D"):
                debug_mode = not debug_mode
                print(f"[SYSTEM] Debug overlay: {'ON' if debug_mode else 'OFF'}")
            elif key == ord("r") or key == ord("R"):
                tracker.clear()
                prev_states.clear()
                prev_hand_near.clear()
                prev_sustained.clear()
                prev_object.clear()
                print("[SYSTEM] Tracking reset.")

    except KeyboardInterrupt:
        print("\n[SYSTEM] Keyboard interrupt — shutting down…")
    finally:
        # ---- Clean shutdown ----
        print("[SYSTEM] Releasing resources…")
        cap.release()
        cv2.destroyAllWindows()
        print("[SYSTEM] Done. Goodbye.")
        print(f"[SYSTEM] Events logged to: {logger.csv_path}")
        print(f"[SYSTEM] Evidence saved to: {EVIDENCE_DIR}/")


if __name__ == "__main__":
    main()
