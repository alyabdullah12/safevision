"""
cctv_dashboard.py — Research-Grade Real-Time CCTV Command Center Application

Flask-powered Web Command Center implementing Requirement 14:
  - Real-time video streaming with live multi-person tracking HUD
  - Per-person status cards (Action, Expression, Nearby Objects, Scene, Risk Score 0-100)
  - Explainable AI panel detailing observable contributing factors
  - Activity timeline & event history with millisecond timestamps
  - Seamless switching between live physical webcam (cam 0) and benchmark surveillance scenarios
"""

from __future__ import annotations

import collections
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request

from surveillance_engine import MultimodalSurveillanceEngine
from risk_scoring_engine import RiskAssessmentResult

app = Flask(__name__)

# Global thread-safe state
_state_lock = threading.Lock()
_frame_lock = threading.Lock()
_current_annotated_frame: Optional[np.ndarray] = None

_active_source = "test_sequences/aggressive_altercation.mp4"
_stop_stream = threading.Event()
_stream_thread: Optional[threading.Thread] = None

_live_state = {
    "fps": 0.0,
    "scene": "empty_room",
    "persons": [],
    "active_reasons": [],
    "recent_events": collections.deque(maxlen=50)
}

_engine: Optional[MultimodalSurveillanceEngine] = None

def get_engine() -> MultimodalSurveillanceEngine:
    global _engine
    if _engine is None:
        _engine = MultimodalSurveillanceEngine(models_dir="models")
    return _engine


def _surveillance_worker(source_path: str):
    """Background worker continuously reading frames and running MultimodalSurveillanceEngine."""
    global _current_annotated_frame, _live_state
    engine = get_engine()

    is_cam = source_path.isdigit()
    src = int(source_path) if is_cam else source_path

    cap = cv2.VideoCapture(src)
    fps_history = collections.deque(maxlen=20)
    print(f"[CCTV Worker] Started streaming source: {source_path}")

    while not _stop_stream.is_set():
        t0 = time.time()
        ret, frame = cap.read()
        if not ret or frame is None:
            if not is_cam:
                # Loop test benchmark video continuously
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.03)
                continue
            else:
                time.sleep(0.05)
                continue

        # Resize to standard surveillance resolution
        frame = cv2.resize(frame, (640, 480))
        annotated_frame, assessments = engine.process_frame(frame)

        with _frame_lock:
            _current_annotated_frame = annotated_frame

        # Compute FPS
        dt = time.time() - t0
        if dt > 0:
            fps_history.append(1.0 / dt)
        cur_fps = float(np.mean(fps_history)) if fps_history else 0.0

        # Update JSON State for UI
        persons_data = []
        all_reasons = []

        for a in assessments:
            # Find matching state
            p_state = engine.tracked_people.get(a.track_id)
            action_name = p_state.last_action if p_state else "standing"
            expr_name = p_state.last_expression if p_state else "unknown"
            temp_name = p_state.last_temporal_pattern if p_state else "Normal"
            nearby_objs = p_state.nearby_objects if p_state else []

            p_entry = {
                "id": a.track_id,
                "risk_score": a.risk_score,
                "risk_level": a.risk_level,
                "action": action_name.capitalize(),
                "expression": expr_name,
                "temporal_pattern": temp_name,
                "nearby_objects": nearby_objs,
                "components": a.component_scores
            }
            persons_data.append(p_entry)

            if a.is_abnormal:
                for r in a.observable_reasons:
                    if r not in all_reasons:
                        all_reasons.append(r)

                # Log event to timeline
                now_str = datetime.datetime.now().strftime("%H:%M:%S")
                ev_entry = {
                    "ts": now_str,
                    "person_id": a.track_id,
                    "score": a.risk_score,
                    "description": f"{a.risk_level.upper()} detected ({action_name}, {temp_name})"
                }
                with _state_lock:
                    _live_state["recent_events"].appendleft(ev_entry)

        with _state_lock:
            _live_state["fps"] = round(cur_fps, 1)
            _live_state["scene"] = engine.current_scene_label
            _live_state["persons"] = persons_data
            _live_state["active_reasons"] = all_reasons

        # Moderate stream speed
        time.sleep(0.02)

    cap.release()
    print(f"[CCTV Worker] Stopped streaming source: {source_path}")


def start_streaming(source: str):
    global _stream_thread, _stop_stream, _active_source
    _stop_stream.set()
    if _stream_thread and _stream_thread.is_alive():
        _stream_thread.join(timeout=1.5)

    _active_source = source
    _stop_stream.clear()
    _stream_thread = threading.Thread(target=_surveillance_worker, args=(source,), daemon=True)
    _stream_thread.start()


@app.route("/")
def index():
    return render_template("cctv_dashboard.html")


@app.route("/video_feed")
def video_feed():
    def _gen():
        while True:
            with _frame_lock:
                frame = _current_annotated_frame
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
            time.sleep(0.033)

    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/cctv_state")
def api_cctv_state():
    with _state_lock:
        data = {
            "fps": _live_state["fps"],
            "scene": _live_state["scene"],
            "persons": _live_state["persons"],
            "active_reasons": _live_state["active_reasons"],
            "recent_events": list(_live_state["recent_events"])[:12]
        }
    return jsonify(data)


@app.route("/api/set_source", methods=["POST"])
def api_set_source():
    body = request.get_json(force=True)
    new_source = body.get("source", "0")
    start_streaming(new_source)
    return jsonify({"ok": True, "source": new_source})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    engine = get_engine()
    engine.tracked_people.clear()
    with _state_lock:
        _live_state["persons"].clear()
        _live_state["recent_events"].clear()
        _live_state["active_reasons"].clear()
    return jsonify({"ok": True, "msg": "Tracking reset"})


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    with _frame_lock:
        frame = _current_annotated_frame
    if frame is None:
        return jsonify({"ok": False, "msg": "No frame available"}), 400

    evidence_dir = Path("evidence")
    evidence_dir.mkdir(exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"snapshot_{ts}.jpg"
    fpath = evidence_dir / fname
    cv2.imwrite(str(fpath), frame)
    return jsonify({"ok": True, "filename": fname})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CCTV Command Center Server")
    parser.add_argument("--port", type=int, default=5000, help="Web server port")
    parser.add_argument("--source", type=str, default="test_sequences/aggressive_altercation.mp4", help="Default video source")
    args = parser.parse_args()

    # Preload engine and launch worker
    get_engine()
    start_streaming(args.source)

    print(f"\n=======================================================")
    print(f"[CCTV DASHBOARD LIVE] http://127.0.0.1:{args.port}")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
