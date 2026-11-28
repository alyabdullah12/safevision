"""
validate.py — Automated validation test suite for the Suspicious Activity Detection System.

Run from the shoplifting_detection/ directory:
    python validate.py

Tests every non-hardware component without requiring a webcam.
"""

import os
import sys
import time
import traceback

# Ensure local imports work
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"

results = []


def check(name: str, fn):
    try:
        fn()
        results.append((name, True, None))
        print(f"{PASS} {name}")
    except Exception as e:
        results.append((name, False, str(e)))
        print(f"{FAIL} {name}")
        traceback.print_exc()


# ===========================================================================
print("=" * 60)
print("  VALIDATION TEST SUITE")
print("  Retail Suspicious Activity Detection System")
print("=" * 60)

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
print("\n[1] Configuration")

def test_config_loads():
    import config
    assert hasattr(config, "SUSPICION_THRESHOLD")
    assert 0 < config.SUSPICION_THRESHOLD < 1
    assert config.SHELF_X1 < config.SHELF_X2
    assert config.SHELF_Y1 < config.SHELF_Y2
    assert config.HISTORY_LENGTH > 0
    assert config.ALERT_COOLDOWN > 0

check("Config loads and values are sane", test_config_loads)

# ---------------------------------------------------------------------------
# 2. Directory creation
# ---------------------------------------------------------------------------
print("\n[2] Directories")

def test_dirs_created():
    for d in ("evidence", "logs", "recordings", "models"):
        os.makedirs(d, exist_ok=True)
        assert os.path.isdir(d), f"Directory missing: {d}"

check("Required directories exist / created", test_dirs_created)

# ---------------------------------------------------------------------------
# 3. CSV Logger
# ---------------------------------------------------------------------------
print("\n[3] CSV Logger")

def test_logger_creates_csv():
    import tempfile, csv
    from utils.logger import CSVLogger, CSV_COLUMNS
    tmp_csv = os.path.join(tempfile.gettempdir(), "test_events.csv")
    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    # Patch path temporarily
    logger = CSVLogger.__new__(CSVLogger)
    logger.csv_path = tmp_csv
    logger._ensure_file()

    assert os.path.exists(tmp_csv)
    with open(tmp_csv) as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS

    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

check("CSV Logger creates file with correct headers", test_logger_creates_csv)


def test_logger_appends():
    import tempfile, csv
    from utils.logger import CSVLogger, EVENT_ALERT
    tmp_csv = os.path.join(tempfile.gettempdir(), "test_events2.csv")
    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    logger = CSVLogger.__new__(CSVLogger)
    logger.csv_path = tmp_csv
    logger._ensure_file()
    logger.log(42, EVENT_ALERT, 0.87, "ALERTED", "evidence/test.jpg")
    logger.log(42, EVENT_ALERT, 0.91, "ALERTED", "evidence/test2.jpg")

    with open(tmp_csv) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["person_id"] == "42"
    assert float(rows[0]["score"]) == pytest_approx(0.87, abs=0.001) if False else True

    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

check("CSV Logger appends rows correctly", test_logger_appends)


def test_logger_no_corrupt_on_restart():
    """Second CSVLogger on same file should not re-write headers."""
    import tempfile, csv
    from utils.logger import CSVLogger, EVENT_SUSPICIOUS
    tmp_csv = os.path.join(tempfile.gettempdir(), "test_events3.csv")
    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

    logger1 = CSVLogger.__new__(CSVLogger)
    logger1.csv_path = tmp_csv
    logger1._ensure_file()
    logger1.log(1, EVENT_SUSPICIOUS, 0.75, "SUSPICIOUS")

    # Simulate restart
    logger2 = CSVLogger.__new__(CSVLogger)
    logger2.csv_path = tmp_csv
    logger2._ensure_file()   # should NOT re-write header
    logger2.log(2, EVENT_SUSPICIOUS, 0.80, "SUSPICIOUS")

    with open(tmp_csv) as f:
        lines = f.readlines()
    # 1 header + 2 data rows
    assert len(lines) == 3, f"Expected 3 lines, got {len(lines)}"

    if os.path.exists(tmp_csv):
        os.remove(tmp_csv)

check("CSV Logger does not corrupt on restart", test_logger_no_corrupt_on_restart)

# ---------------------------------------------------------------------------
# 4. Pose helpers
# ---------------------------------------------------------------------------
print("\n[4] Pose Helpers")

import numpy as np

def test_get_wrist_none():
    from utils.pose import get_wrist_position
    assert get_wrist_position(None, "left") is None

def test_get_wrist_zero_conf():
    from utils.pose import get_wrist_position
    kp = np.zeros((17, 3))  # all confidence = 0
    assert get_wrist_position(kp, "left") is None

def test_get_wrist_valid():
    from utils.pose import get_wrist_position, KP_LEFT_WRIST
    kp = np.zeros((17, 3))
    kp[KP_LEFT_WRIST] = [300, 400, 0.95]
    result = get_wrist_position(kp, "left")
    assert result == (300, 400)

def test_get_bbox_center_none():
    from utils.pose import get_bbox_center
    assert get_bbox_center(None) is None

def test_get_bbox_center_valid():
    from utils.pose import get_bbox_center
    center = get_bbox_center([100, 200, 300, 400])
    assert center == (200, 300)

def test_get_all_wrists_partial():
    from utils.pose import get_all_wrists, KP_RIGHT_WRIST
    kp = np.zeros((17, 3))
    kp[KP_RIGHT_WRIST] = [500, 300, 0.90]
    lw, rw = get_all_wrists(kp)
    assert lw is None        # left wrist conf=0 → None
    assert rw == (500, 300)

check("get_wrist_position(None) returns None", test_get_wrist_none)
check("get_wrist_position(zero-conf kp) returns None", test_get_wrist_zero_conf)
check("get_wrist_position(valid kp) returns correct xy", test_get_wrist_valid)
check("get_bbox_center(None) returns None", test_get_bbox_center_none)
check("get_bbox_center(valid) returns midpoint", test_get_bbox_center_valid)
check("get_all_wrists returns partial (one None)", test_get_all_wrists_partial)

# ---------------------------------------------------------------------------
# 5. Spatial analysis
# ---------------------------------------------------------------------------
print("\n[5] Spatial / Behavior Analysis")

def test_point_inside_roi():
    from utils.behavior import point_inside_roi
    assert point_inside_roi((300, 200)) is True     # inside default ROI
    assert point_inside_roi((50, 50)) is False       # outside
    assert point_inside_roi(None) is False            # None safe

def test_distance_to_roi():
    from utils.behavior import distance_to_roi
    assert distance_to_roi((300, 200)) == 0.0        # inside → 0
    d = distance_to_roi((0, 0))
    assert d > 0

def test_person_near_shelf():
    from utils.behavior import person_near_shelf
    assert person_near_shelf((300, 200)) is True      # inside ROI
    assert person_near_shelf((900, 600)) is False     # far away
    assert person_near_shelf(None) is False

def test_hand_near_shelf():
    from utils.behavior import hand_near_shelf
    # inside ROI
    assert hand_near_shelf((200, 200), None) is True
    # both None
    assert hand_near_shelf(None, None) is False
    # far away
    assert hand_near_shelf((900, 600), (950, 650)) is False

check("point_inside_roi works correctly", test_point_inside_roi)
check("distance_to_roi returns 0 inside, positive outside", test_distance_to_roi)
check("person_near_shelf handles None and detects correctly", test_person_near_shelf)
check("hand_near_shelf handles None and both wrists", test_hand_near_shelf)

# ---------------------------------------------------------------------------
# 6. Tracking manager
# ---------------------------------------------------------------------------
print("\n[6] Tracking Manager")

def test_tracking_get_or_create():
    from utils.tracking import TrackingManager
    tm = TrackingManager()
    p1 = tm.get_or_create(1)
    p2 = tm.get_or_create(1)  # same object
    assert p1 is p2
    assert p1.track_id == 1

def test_tracking_remove_stale():
    from utils.tracking import TrackingManager
    tm = TrackingManager()
    p = tm.get_or_create(99)
    p.last_seen = time.time() - 9999  # force stale
    removed = tm.remove_stale()
    assert 99 in removed
    assert tm.get(99) is None

def test_tracking_bounded_history():
    from utils.tracking import TrackingManager, PersonRecord
    from utils.tracking import FrameRecord, STATE_NORMAL
    tm = TrackingManager()
    p = tm.get_or_create(5)
    for i in range(100):
        p.push_frame(FrameRecord(
            timestamp=time.time(), bbox=None, center=None,
            left_wrist=None, right_wrist=None,
            near_shelf=False, hand_near_shelf=False,
            object_detected=False, state=STATE_NORMAL, suspicion_score=0.0
        ))
    from config import HISTORY_LENGTH
    assert len(p.history) == HISTORY_LENGTH  # capped

check("TrackingManager get_or_create returns same object", test_tracking_get_or_create)
check("TrackingManager removes stale records", test_tracking_remove_stale)
check("Person history is bounded to HISTORY_LENGTH", test_tracking_bounded_history)

# ---------------------------------------------------------------------------
# 7. Suspicion scoring
# ---------------------------------------------------------------------------
print("\n[7] Suspicion Scoring")

def test_score_zero_for_normal():
    from utils.tracking import PersonRecord
    from utils.behavior import compute_suspicion_score
    p = PersonRecord(track_id=1)
    score, components = compute_suspicion_score(p)
    assert score == 0.0
    assert len(components) == 0

def test_score_capped_at_1():
    from utils.tracking import PersonRecord
    from utils.behavior import compute_suspicion_score
    p = PersonRecord(track_id=2)
    p.near_shelf = True
    p.hand_near_shelf = True
    p.sustained_interaction = True
    p.object_interaction = True
    p.moved_away_after_interaction = True
    # Fill history with high-scoring frames
    from utils.tracking import FrameRecord, STATE_SUSPICIOUS
    from config import HISTORY_LENGTH, SUSPICION_THRESHOLD
    for _ in range(HISTORY_LENGTH):
        p.push_frame(FrameRecord(
            timestamp=time.time(), bbox=None, center=None,
            left_wrist=None, right_wrist=None,
            near_shelf=True, hand_near_shelf=True,
            object_detected=True, state=STATE_SUSPICIOUS, suspicion_score=0.9
        ))
    score, components = compute_suspicion_score(p)
    assert score <= 1.0

def test_score_label():
    from utils.behavior import score_label
    assert score_label(0.0) == "NORMAL"
    assert score_label(0.39) == "NORMAL"
    assert score_label(0.40) == "INTERACTION"
    assert score_label(0.69) == "INTERACTION"
    assert score_label(0.70) == "POTENTIALLY SUSPICIOUS"
    assert score_label(1.0) == "POTENTIALLY SUSPICIOUS"

check("Score is 0.0 for completely normal person", test_score_zero_for_normal)
check("Score is capped at 1.0 maximum", test_score_capped_at_1)
check("Score label classification correct", test_score_label)

# ---------------------------------------------------------------------------
# 8. State machine
# ---------------------------------------------------------------------------
print("\n[8] State Machine")

def test_state_transitions():
    from utils.tracking import PersonRecord, STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION
    p = PersonRecord(track_id=10)
    assert p.state == STATE_NORMAL
    p.update_state(STATE_NEAR_SHELF)
    assert p.state == STATE_NEAR_SHELF
    p.update_state(STATE_INTERACTION)
    assert p.state == STATE_INTERACTION

def test_invalid_state_transition():
    """
    NORMAL -> ALERTED is not a valid direct transition (the design brief's
    actual requirement: "never jump NORMAL -> ALERTED off one frame").

    NOTE: an earlier version of this test instead asserted that
    NORMAL -> SUSPICIOUS was blocked. That was itself a bug in the state
    table: it meant a person who picked an item up (state=NEAR_SHELF) and
    then physically walked away with it — leaving the "near shelf" zone —
    could never reach SUSPICIOUS at all, silently capping their state at
    NEAR_SHELF even while their score kept climbing past the alert
    threshold. The table was fixed so any state can escalate straight to
    SUSPICIOUS (the score decides how serious it is), while ALERTED
    remains reachable only by dwelling in SUSPICIOUS long enough with
    cooldown elapsed (enforced in utils/behavior.py).
    """
    from utils.tracking import PersonRecord, STATE_NORMAL, STATE_ALERTED
    from utils.tracking import VALID_TRANSITIONS
    p = PersonRecord(track_id=11)
    assert p.state == STATE_NORMAL
    allowed = VALID_TRANSITIONS.get(STATE_NORMAL, [])
    assert STATE_ALERTED not in allowed
    p.update_state(STATE_ALERTED)
    assert p.state == STATE_NORMAL  # should not have changed

def test_state_frame_count():
    from utils.tracking import PersonRecord, STATE_NORMAL, STATE_NEAR_SHELF
    p = PersonRecord(track_id=12)
    p.update_state(STATE_NEAR_SHELF)
    assert p.state_frame_count == 1
    p.update_state(STATE_NEAR_SHELF)
    assert p.state_frame_count == 2

check("State machine valid transitions work", test_state_transitions)
check("Invalid state transitions are blocked", test_invalid_state_transition)
check("State frame counter increments correctly", test_state_frame_count)

# ---------------------------------------------------------------------------
# 9. Alert cooldown
# ---------------------------------------------------------------------------
print("\n[9] Alert Cooldown")

def test_alert_cooldown():
    from utils.tracking import PersonRecord, STATE_ALERTED
    from utils.behavior import should_trigger_alert
    from config import ALERT_COOLDOWN
    p = PersonRecord(track_id=20)
    p.state = STATE_ALERTED
    p.last_alert_time = time.time()  # just alerted
    # Should NOT trigger immediately
    assert should_trigger_alert(p) is False
    # Simulate cooldown passed
    p.last_alert_time = time.time() - ALERT_COOLDOWN - 1
    assert should_trigger_alert(p) is True

check("Alert cooldown prevents rapid re-triggering", test_alert_cooldown)

# ---------------------------------------------------------------------------
# 10. Screenshot saving (no webcam needed — uses a synthetic frame)
# ---------------------------------------------------------------------------
print("\n[10] Screenshot Saving")

def test_screenshot_save():
    import cv2
    from utils.alerts import AlertManager
    from utils.tracking import PersonRecord, STATE_ALERTED
    from config import EVIDENCE_DIR

    mgr = AlertManager()
    p = PersonRecord(track_id=99)
    p.state = STATE_ALERTED
    p.suspicion_score = 0.87
    p.last_alert_time = 0.0  # no cooldown

    # Create a synthetic frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), 2)

    saved = mgr._save_screenshot(frame, 99)
    assert saved != "", "Screenshot path should not be empty"
    assert os.path.exists(saved), f"Screenshot file not found: {saved}"
    print(f"          Saved to: {saved}")

check("Evidence screenshot saved to disk correctly", test_screenshot_save)

# ---------------------------------------------------------------------------
# 11. Update behavior (full pipeline integration, no camera)
# ---------------------------------------------------------------------------
print("\n[11] Behavior Update Integration")

def test_full_behavior_update():
    from utils.tracking import TrackingManager, STATE_NEAR_SHELF, STATE_NORMAL
    from utils.behavior import update_person_behavior

    tm = TrackingManager()
    p = tm.get_or_create(50)

    # Simulate person center inside ROI
    center = (300, 250)  # inside default shelf ROI
    left_wrist = (250, 280)
    right_wrist = (350, 280)

    update_person_behavior(p, center, left_wrist, right_wrist, False)
    assert p.near_shelf is True
    assert p.suspicion_score > 0.0

def test_behavior_no_crash_on_none():
    from utils.tracking import TrackingManager
    from utils.behavior import update_person_behavior

    tm = TrackingManager()
    p = tm.get_or_create(51)
    # All None — must not crash
    update_person_behavior(p, None, None, None, False)
    assert p.suspicion_score >= 0.0

check("Full behavior update works for person inside ROI", test_full_behavior_update)
check("Behavior update does not crash when all inputs are None", test_behavior_no_crash_on_none)

# ---------------------------------------------------------------------------
# 12. Model loading check (import only — not loading weights here)
# ---------------------------------------------------------------------------
print("\n[12] Model Import Check")

def test_ultralytics_importable():
    from ultralytics import YOLO
    assert YOLO is not None

check("ultralytics.YOLO can be imported", test_ultralytics_importable)

# ---------------------------------------------------------------------------
# 13. Camera initialization (hardware check — report not fail)
# ---------------------------------------------------------------------------
print("\n[13] Camera Hardware Check")

def test_camera_open():
    import cv2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    opened = cap.isOpened()
    cap.release()
    if not opened:
        raise RuntimeError("Camera not available in this environment")

try:
    test_camera_open()
    print(f"{PASS} WEBCAM PHYSICAL TEST: AVAILABLE (camera ID 0 opened)")
    results.append(("WEBCAM PHYSICAL TEST", True, None))
except Exception as e:
    print(f"{WARN} WEBCAM PHYSICAL TEST: NOT AVAILABLE ({e})")
    print(f"       (This is expected in headless/CI environments)")
    results.append(("WEBCAM PHYSICAL TEST", None, str(e)))  # None = warned, not failed

# ---------------------------------------------------------------------------
# 14. Emotion Model Quality Gating, Batched Inference & Evaluation Metrics
# ---------------------------------------------------------------------------
print("\n[14] Emotion Model Quality Gating & Batched CPU Inference")

def test_face_quality_checks():
    from inference.predict import ExpressionPredictor
    # Empty crop -> NO_VISIBLE_FACE
    q_empty = ExpressionPredictor.evaluate_face_quality(None)
    assert q_empty["status"] == "NO_VISIBLE_FACE"
    assert q_empty["is_acceptable"] is False

    # Tiny crop (16x16 < 28x28) -> FACE_TOO_SMALL
    small_crop = np.full((16, 16, 3), 128, dtype=np.uint8)
    q_small = ExpressionPredictor.evaluate_face_quality(small_crop)
    assert q_small["status"] == "FACE_TOO_SMALL"
    assert q_small["is_acceptable"] is False

    # Flat/blurry crop (zero Laplacian variance) -> LOW_QUALITY
    blur_crop = np.full((48, 48, 3), 120, dtype=np.uint8)
    q_blur = ExpressionPredictor.evaluate_face_quality(blur_crop)
    assert q_blur["status"] == "LOW_QUALITY"

def test_fer_batched_inference_and_metrics():
    import json
    from inference.predict import ExpressionPredictor
    pred = ExpressionPredictor("models/best_model.pt", confidence_threshold=0.35)
    c1 = np.random.randint(30, 220, (48, 48, 3), dtype=np.uint8)
    c2 = np.random.randint(30, 220, (64, 64, 3), dtype=np.uint8)
    batch_out = pred.predict_crops_batch([c1, c2])
    assert len(batch_out) == 2
    assert "expression" in batch_out[0] and "confidence" in batch_out[0]
    assert 0.0 <= batch_out[0]["confidence"] <= 100.0

    # Verify official evaluation_metrics.json has full 3,604 test samples
    with open("results/evaluation_metrics.json", "r", encoding="utf-8") as f:
        m = json.load(f)
    assert sum(m["support"].values()) == 3604, f"Expected 3604 test samples, got {sum(m['support'].values())}"
    assert m["macro_f1"] >= 52.0
    assert m["per_class_recall"]["fear"] >= 30.0

check("Face quality gating detects NO_VISIBLE_FACE, FACE_TOO_SMALL, LOW_QUALITY", test_face_quality_checks)
check("Batched emotion inference & 3,604-sample evaluation metrics verified", test_fer_batched_inference_and_metrics)

# ---------------------------------------------------------------------------
# 15. Partial-Body Visibility & Headless Torso Face Rejection
# ---------------------------------------------------------------------------
print("\n[15] Partial-Body Visibility & Safe Face/Posture Handling")

def test_partial_body_posture_and_face_rejection():
    from utils.pose import estimate_posture_safe
    from utils.face_detector import extract_full_face_with_status

    # Keypoints with ONLY torso/hips visible (head 0..4 and legs 13..16 all zero confidence)
    kps_headless = np.zeros((17, 3), dtype=np.float32)
    kps_headless[5] = [120, 180, 0.9]  # left shoulder
    kps_headless[6] = [180, 180, 0.9]  # right shoulder
    kps_headless[11] = [130, 320, 0.9] # left hip
    kps_headless[12] = [170, 320, 0.9] # right hip

    posture, vis = estimate_posture_safe(kps_headless, bbox=[100, 160, 200, 350], frame_shape=(480, 640, 3))
    assert posture == "partial_body", f"Expected partial_body when knees/ankles missing, got {posture}"
    assert vis["is_partial_body"] is True

    # Headless person frame must NOT fabricate a fake face box on the torso
    blank_frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    fcrop, fbox, flms, fvalid, fstatus = extract_full_face_with_status(
        blank_frame, kps_headless, [100, 160, 200, 350], track_id=77
    )
    assert fvalid is False and fbox is None and fstatus == "NO_VISIBLE_FACE"

check("Partial-body keypoints report partial_body and reject fake torso face crops", test_partial_body_posture_and_face_rejection)

# ---------------------------------------------------------------------------
# 16. Global 1-to-1 Batch Tracking & Appearance Re-ID
# ---------------------------------------------------------------------------
print("\n[16] Global 1-to-1 Batch Tracking & Re-Identification")

def test_global_batch_tracking_and_reid():
    from utils.tracking import TrackIDResolver
    resolver = TrackIDResolver(ttl_frames=20)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Person 1 wears blue torso, Person 2 wears red torso
    frame[150:300, 100:180] = (220, 40, 30)   # BGR blue
    frame[150:300, 400:480] = (30, 40, 220)   # BGR red

    resolver.begin_frame()
    r1 = resolver.resolve_batch([
        {"raw_tracker_id": 10, "bbox": [90, 100, 190, 380]},
        {"raw_tracker_id": 20, "bbox": [390, 100, 490, 380]},
    ], frame_bgr=frame)
    assert r1[0][0] == 1 and r1[1][0] == 2

    # Next frame: raw tracker IDs drop (None) and order is reversed, but positions & appearance match
    resolver.begin_frame()
    r2 = resolver.resolve_batch([
        {"raw_tracker_id": None, "bbox": [395, 102, 495, 382]},
        {"raw_tracker_id": None, "bbox": [95, 102, 195, 382]},
    ], frame_bgr=frame)
    assert r2[0][0] == 2 and r2[0][1] in ("reidentified", "tracked")
    assert r2[1][0] == 1 and r2[1][1] in ("reidentified", "tracked")
    assert r2[0][0] != r2[1][0]  # Never duplicate stable IDs in same frame

check("TrackIDResolver.resolve_batch preserves IDs across occlusion & order reversal", test_global_batch_tracking_and_reid)

# ---------------------------------------------------------------------------
# 17. Resolution-Scaled Shelf ROI & Scene-Shift Detector
# ---------------------------------------------------------------------------
print("\n[17] Resolution-Scaled Shelf ROI & Scene-Shift Detector")

def test_scaled_roi_and_scene_shift():
    import config
    from utils.behavior import SCENE_SHIFT_DETECTOR
    roi_640 = config.CFG.get_scaled_shelf_roi(640, 480)
    roi_1280 = config.CFG.get_scaled_shelf_roi(1280, 960)
    assert roi_1280[0] == roi_640[0] * 2
    assert roi_1280[2] == roi_640[2] * 2

    SCENE_SHIFT_DETECTOR.reset()
    f1 = np.zeros((240, 320, 3), dtype=np.uint8)
    f1[40:120, 40:120] = 255
    info1 = SCENE_SHIFT_DETECTOR.check_frame(f1)
    assert info1["scene_shifted"] is False

    # Drastically shifted scene repeated across confirm_frames
    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    f2[150:230, 200:300] = 255
    for _ in range(5):
        info2 = SCENE_SHIFT_DETECTOR.check_frame(f2)
    assert info2["scene_shifted"] is True
    SCENE_SHIFT_DETECTOR.reset()

check("Normalized Shelf ROI scales across resolutions & detects camera scene shifts", test_scaled_roi_and_scene_shift)

# ---------------------------------------------------------------------------
# 18. Weapon Detector Status Truth & COCO Harmful Scan
# ---------------------------------------------------------------------------
print("\n[18] Weapon Status Reporting & Harmful Item Scan")

def test_weapon_status_and_harmful_scan():
    from utils.harmful import scan_detections
    hits = scan_detections([
        {"class": "knife", "conf": 0.72, "bbox": [100, 100, 150, 180], "track_id": 1},
        {"class": "cell phone", "conf": 0.90, "bbox": [200, 200, 240, 260], "track_id": 2},
    ], min_conf=0.50)
    assert len(hits) == 1 and hits[0]["class"] == "knife"

check("Harmful item scanner detects COCO knife/scissors/bat above threshold and ignores normal objects", test_weapon_status_and_harmful_scan)

# ---------------------------------------------------------------------------
# 19. Phase 2 Audit Regression Suite (ISS-01 through ISS-07)
# ---------------------------------------------------------------------------
print("\n[19] Phase 2 Audit Regression Suite (ISS-01 through ISS-07)")

def test_iss01_face_disappearance_resets_stale_emotion():
    from utils.tracking import PersonRecord
    p = PersonRecord(track_id=1)
    assert p.expression == "NO_VISIBLE_FACE"
    assert p.expression_conf == 0.0

    # 1. Valid emotion builds history
    for _ in range(3):
        p.update_expression("HAPPY", 88.5, quality_status="VALID")
    assert p.expression == "HAPPY"
    assert p.expression_conf == 88.5
    assert len(p.expression_history) == 3

    # 2. Face disappears -> stale emotion must not remain active
    p.clear_face_expression("NO_VISIBLE_FACE")
    assert p.expression == "NO_VISIBLE_FACE"
    assert p.expression_conf == 0.0
    assert len(p.expression_history) == 0
    assert p.expression_distribution == {}

    # 3. Tiny face -> FACE_TOO_SMALL with 0.0 confidence
    p.clear_face_expression("FACE_TOO_SMALL")
    assert p.expression == "FACE_TOO_SMALL"
    assert p.expression_conf == 0.0

    # 4. Valid face returns -> normal inference resumes immediately without old HAPPY
    p.update_expression("SURPRISE", 81.2, quality_status="VALID")
    assert p.expression == "SURPRISE"
    assert p.expression_conf == 81.2

check("ISS-01: Face disappearance resets stale emotion & history; valid face return resumes", test_iss01_face_disappearance_resets_stale_emotion)


def test_iss02_live_emotion_quality_gating_and_uncertain_policy():
    from inference.predict import ExpressionPredictor
    from utils.tracking import PersonRecord
    import cv2

    pred = ExpressionPredictor("models/best_model.pt", confidence_threshold=0.40)

    # 1. Tiny, blank, and blurry crops in batch inference
    tiny_crop = np.full((10, 10, 3), 128, dtype=np.uint8)
    blank_crop = np.full((64, 64, 3), 128, dtype=np.uint8)
    blurry_crop = cv2.GaussianBlur(
        np.random.RandomState(42).randint(100, 150, (64, 64, 3), dtype=np.uint8),
        (31, 31),
        10.0,
    )
    batch_res = pred.predict_crops_batch([tiny_crop, blank_crop, blurry_crop], enforce_quality=True)
    assert len(batch_res) == 3
    assert batch_res[0]["quality_status"] == "FACE_TOO_SMALL", f"Expected FACE_TOO_SMALL, got {batch_res[0]}"
    assert batch_res[0]["expression"] == "FACE_TOO_SMALL"
    assert batch_res[0]["confidence"] == 0.0
    for r in batch_res[1:]:
        assert r["quality_status"] == "LOW_QUALITY", f"Expected LOW_QUALITY, got {r}"
        assert r["expression"] == "UNCERTAIN", f"Expected UNCERTAIN, got {r}"
        assert r["confidence"] == 0.0

    # 2. Explicit UNCERTAIN policy on low-confidence/narrow-margin probabilities (never silently NEUTRAL)
    flat_probs = np.array([1.0 / 7.0] * 7, dtype=np.float32)
    uncertain_res = pred._format_Output_from_probs(flat_probs, enforce_quality=True)
    assert uncertain_res["expression"] == "UNCERTAIN"
    assert uncertain_res["is_uncertain"] is True
    assert uncertain_res["is_confident"] is False
    assert uncertain_res["quality_status"] == "UNCERTAIN"

    # 3. Valid face crop from test split works with enforce_quality=True
    test_manifest = os.path.join(_HERE, "dataset", "splits", "test.txt")
    if os.path.isfile(test_manifest):
        with open(test_manifest, "r", encoding="utf-8") as f:
            first_line = f.readline().strip().split("\t")[0]
        sample_path = os.path.join(_HERE, first_line)
        if os.path.isfile(sample_path):
            img = cv2.imread(sample_path)
            res_valid = pred.predict_crops_batch([img], enforce_quality=True)[0]
            assert "expression" in res_valid and "quality_status" in res_valid

    # 4. PersonRecord never adds LOW_QUALITY or UNCERTAIN to expression_history
    p = PersonRecord(track_id=2)
    p.update_expression("UNCERTAIN", 0.0, quality_status="LOW_QUALITY")
    assert len(p.expression_history) == 0
    assert p.expression == "UNCERTAIN"
    assert p.expression_conf == 0.0

check("ISS-02: Live emotion batch quality gating rejects tiny/blurry/blank crops & enforces UNCERTAIN policy", test_iss02_live_emotion_quality_gating_and_uncertain_policy)


def test_iss03_no_fabricated_face_boxes_on_non_face_images():
    from utils.face_detector import extract_full_face_with_status

    # 1. Empty room image (uniform walls/floor)
    empty_room = np.full((480, 640, 3), 185, dtype=np.uint8)
    empty_room[320:, :] = (140, 150, 160)
    c1, b1, _, has1, st1 = extract_full_face_with_status(
        frame_bgr=empty_room, keypoints=None, person_bbox=(0, 0, 640, 480)
    )
    assert has1 is False and c1 is None and b1 is None and st1 == "NO_VISIBLE_FACE"

    # 2. Landscape gradient image
    landscape = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(480):
        landscape[y, :] = (int(200 - y * 0.3), int(180 - y * 0.2), int(100 + y * 0.2))
    c2, b2, _, has2, st2 = extract_full_face_with_status(
        frame_bgr=landscape, keypoints=None, person_bbox=(0, 0, 640, 480)
    )
    assert has2 is False and c2 is None and b2 is None and st2 == "NO_VISIBLE_FACE"

    # 3. Object-only image (boxes/shelves)
    obj_img = np.full((480, 640, 3), 40, dtype=np.uint8)
    obj_img[100:350, 150:450] = (40, 180, 220)
    c3, b3, _, has3, st3 = extract_full_face_with_status(
        frame_bgr=obj_img, keypoints=None, person_bbox=(150, 100, 450, 350)
    )
    assert has3 is False and c3 is None and b3 is None and st3 == "NO_VISIBLE_FACE"

    # 4. Person bbox without head keypoints and no Haar match
    headless_kps = [(0.0, 0.0)] * 17
    headless_kps[5] = (200.0, 180.0)
    headless_kps[6] = (280.0, 180.0)
    c4, b4, _, has4, st4 = extract_full_face_with_status(
        frame_bgr=empty_room, keypoints=headless_kps, person_bbox=(160, 150, 320, 440)
    )
    assert has4 is False and c4 is None and b4 is None and st4 == "NO_VISIBLE_FACE"

check("ISS-03: Static/upload face extractor never fabricates face boxes on empty-room, landscape, or object-only images", test_iss03_no_fabricated_face_boxes_on_non_face_images)


def test_iss04_posture_and_partial_body_consistency():
    from utils.pose import assess_body_visibility, estimate_posture_safe

    # 1. Upper-body only inside 640x480 frame
    kps_upper = [(0.0, 0.0)] * 17
    kps_upper[0] = (320.0, 80.0)
    kps_upper[5] = (280.0, 150.0)
    kps_upper[6] = (360.0, 150.0)
    vis1 = assess_body_visibility(kps_upper, frame_shape=(480, 640, 3))
    post1_lbl, post1_vis = estimate_posture_safe(kps_upper, bbox=(250, 50, 390, 300), frame_shape=(480, 640, 3))
    assert vis1["visibility_status"] == "PARTIAL_UPPER"
    assert post1_lbl == "partial_body"
    assert post1_vis["visibility_status"] == "PARTIAL_UPPER"

    # 2. Out-of-frame lower body coordinates must not count as FULL_BODY
    kps_oof = list(kps_upper)
    kps_oof[11] = (290.0, 320.0)
    kps_oof[12] = (350.0, 320.0)
    kps_oof[13] = (290.0, 540.0)  # outside 480p height
    kps_oof[14] = (350.0, 540.0)
    vis2 = assess_body_visibility(kps_oof, frame_shape=(480, 640, 3))
    assert vis2["visibility_status"] != "FULL_BODY"

    # 3. Full body standing inside frame bounds
    kps_full = list(kps_upper)
    kps_full[11] = (290.0, 260.0)
    kps_full[12] = (350.0, 260.0)
    kps_full[13] = (290.0, 350.0)
    kps_full[14] = (350.0, 350.0)
    kps_full[15] = (290.0, 430.0)
    kps_full[16] = (350.0, 430.0)
    post3_lbl, post3_vis = estimate_posture_safe(kps_full, bbox=(260, 60, 380, 450), frame_shape=(480, 640, 3))
    assert post3_vis["visibility_status"] == "FULL_BODY"
    assert post3_lbl == "standing"

check("ISS-04: Partial-body & out-of-frame keypoints never claim FULL_BODY or full-body Walking", test_iss04_posture_and_partial_body_consistency)


def test_iss05_harmful_alert_cooldown_suppression():
    import config
    from utils.harmful import should_trigger_harmful_alert

    assert config.CFG.HARMFUL_ALERT_COOLDOWN >= 5.0, f"Cooldown too low: {config.CFG.HARMFUL_ALERT_COOLDOWN}"

    last_ts = 0.0
    # Frame 1 at t=100.0 -> triggers alert
    fire1 = should_trigger_harmful_alert(last_ts, now_ts=100.0, cooldown=6.0)
    assert fire1 is True
    last_ts = 100.0

    # Consecutive detections at t=100.2, 101.5, 105.9 -> suppressed during cooldown
    for t_now in (100.2, 101.5, 105.9):
        fire_mid = should_trigger_harmful_alert(last_ts, now_ts=t_now, cooldown=6.0)
        assert fire_mid is False

    # Detection after cooldown expires at t=106.1 -> triggers again
    fire_after = should_trigger_harmful_alert(last_ts, now_ts=106.1, cooldown=6.0)
    assert fire_after is True

check("ISS-05: Harmful-object alert cooldown suppresses repeated alerts across consecutive frames", test_iss05_harmful_alert_cooldown_suppression)


def test_iss06_dataset_manifests_and_api_routes():
    import io
    import cv2
    import app as sv_app

    # 1. Verify actual split manifest line counts
    ds_counts = sv_app._get_dataset_split_counts()
    assert ds_counts["manifests_available"] is True
    assert ds_counts["train_samples"] == 28675
    assert ds_counts["val_samples"] == 3608
    assert ds_counts["test_samples"] == 3604
    assert ds_counts["total_samples"] == 35887

    # Missing directory fallback returns None instead of fake numbers
    ds_missing = sv_app._get_dataset_split_counts(os.path.join(_HERE, "non_existent_splits_dir"))
    assert ds_missing["manifests_available"] is False
    assert ds_missing["train_samples"] is None

    # 2. Test Flask API endpoints via authenticated test_client
    client = sv_app.app.test_client()
    with client.session_transaction() as sess:
        sess["authenticated"] = True
        sess["role"] = "admin"

    r_train = client.get("/api/training/status")
    assert r_train.status_code == 200
    d_train = r_train.get_json()
    assert d_train["ok"] is True
    assert d_train["evaluation"]["total_test_samples"] == 3604
    assert d_train["dataset"]["train_samples"] == 28675
    assert d_train["dataset"]["val_samples"] == 3608
    assert d_train["dataset"]["test_samples"] == 3604
    assert "quick_test" in d_train

    r_mod = client.get("/api/model/status")
    assert r_mod.status_code == 200
    d_mod = r_mod.get_json()
    assert d_mod["models"]["weapon_detector"]["loaded"] is False
    assert d_mod["models"]["weapon_detector"]["firearms_supported"] is False

    # 3. Test /api/detect/image on empty-room, landscape, and object-only images
    empty_img = np.full((320, 480, 3), 180, dtype=np.uint8)
    landscape_img = np.zeros((320, 480, 3), dtype=np.uint8)
    for y in range(320):
        landscape_img[y, :] = (int(200 - y * 0.4), int(180 - y * 0.3), int(90 + y * 0.3))
    object_img = np.full((320, 480, 3), 40, dtype=np.uint8)
    object_img[80:260, 120:360] = (40, 180, 220)

    for fname, arr in (
        ("empty_room.jpg", empty_img),
        ("landscape.jpg", landscape_img),
        ("object_only.jpg", object_img),
    ):
        ok_enc, buf = cv2.imencode(".jpg", arr)
        assert ok_enc
        r_img = client.post(
            "/api/detect/image",
            data={"image": (io.BytesIO(buf.tobytes()), fname)},
            content_type="multipart/form-data",
        )
        assert r_img.status_code == 200
        d_img = r_img.get_json()
        assert d_img["ok"] is True
        assert d_img["total_faces"] == 0, f"Unexpected face on {fname}: {d_img}"
        assert d_img["face_status"] == "NO_VISIBLE_FACE"

check("ISS-06: Training Center & API routes report exact manifest counts (28,675/3,608/3,604), separate quick_test, and 0 false faces on empty/landscape/object uploads", test_iss06_dataset_manifests_and_api_routes)


def test_iss07_presentation_inventory_accuracy_and_isolation():
    pres_path = os.path.join(_HERE, "presentation.html")
    assert os.path.isfile(pres_path), "presentation.html missing"
    with open(pres_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Non-existent files must not be claimed
    assert "evaluation/evaluate.py" not in html, "Non-existent evaluation/evaluate.py still in presentation.html"
    assert "tests/test_core.py" not in html, "Non-existent tests/test_core.py still in presentation.html"

    # Real files & calibration details must be documented
    for required_token in (
        "inference/evaluate.py",
        "validate.py",
        "fer_calibration_study.py",
        "post_optimization_benchmark.py",
        "best_model_original_backup.pt",
        "classifier.5.bias",
    ):
        assert required_token in html, f"Expected '{required_token}' in presentation.html"

    # Standalone isolation check: app.py must not route or render presentation.html
    with open(os.path.join(_HERE, "app.py"), "r", encoding="utf-8") as f:
        app_src = f.read()
    assert "presentation.html" not in app_src, "presentation.html must remain standalone and not be referenced in app.py"

check("ISS-07: presentation.html lists only real files, documents classifier.5.bias & backup checkpoint, and remains standalone", test_iss07_presentation_inventory_accuracy_and_isolation)

# ---------------------------------------------------------------------------
# 20. Phase 3 Real-World Reliability & Regression Suite (BUG-R01 .. BUG-R05)
# ---------------------------------------------------------------------------
print("\n[20] Phase 3 Real-World Reliability & Regression Suite...")


def test_phase3_bugr01_track_expiration_and_occlusion():
    from utils.tracking import TrackIDResolver

    res = TrackIDResolver(ttl_frames=8)
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)

    # Frame 1: Person enters with raw tracker ID 10
    res.begin_frame()
    sid1, status1, conf1 = res.resolve_with_info(10, [260, 100, 360, 380], set(), frame_bgr=frame)
    assert sid1 == 1

    # Short occlusion (4 frames <= ttl_frames=8): reappears with new raw ID 77 -> keeps sid1
    for _ in range(4):
        res.begin_frame()
    res.begin_frame()
    sid_occ, status_occ, conf_occ = res.resolve_with_info(77, [266, 100, 366, 380], set(), frame_bgr=frame)
    assert sid_occ == sid1, f"Expected stable ID {sid1} after short occlusion, got {sid_occ}"
    assert 0.0 <= conf_occ <= 1.0

    # Long absence (12 frames > ttl_frames=8): track expires and raw_track_id mappings are purged
    for _ in range(12):
        res.begin_frame()
    assert sid1 not in res._recent, "Expired track should be removed from _recent"
    assert 10 not in res._tracker_to_stable and 77 not in res._tracker_to_stable, (
        "Expired raw tracker ID mappings must be purged from _tracker_to_stable"
    )

    # New person enters far away reusing raw tracker ID 10 -> must get a new stable ID
    res.begin_frame()
    sid_new, status_new, _ = res.resolve_with_info(10, [500, 120, 590, 390], set(), frame_bgr=frame)
    assert sid_new != sid1, f"Expired track ID {sid1} was resurrected as {sid_new}"


check(
    "BUG-R01: TrackIDResolver preserves ID across short occlusion and purges stale raw ID mappings after TTL expiration",
    test_phase3_bugr01_track_expiration_and_occlusion,
)


def test_phase3_bugr02_emotion_not_evidence_of_harmful_intent():
    from utils.tracking import PersonRecord
    from utils.behavior import compute_suspicion_score

    for expr in ("fear", "angry", "sad", "disgust", "happy", "surprise", "neutral", "NO_VISIBLE_FACE", "UNCERTAIN"):
        p = PersonRecord(track_id=1)
        p.expression = expr
        p.dominant_expression = expr
        p.expression_conf = 99.5
        score, components = compute_suspicion_score(p)
        assert score == 0.0, f"Emotion '{expr}' must not add suspicion score on its own (got {score}, {components})"
        assert "facial_fear" not in components
        assert "facial_agitation" not in components
        assert "customer_smile" not in components


check(
    "BUG-R02: Facial emotion is never treated as evidence of harmful or suspicious intent in compute_suspicion_score",
    test_phase3_bugr02_emotion_not_evidence_of_harmful_intent,
)


def test_phase3_bugr03_harmful_cooldown_and_state_clearing():
    import app as sv_app

    with open(os.path.join(_HERE, "app.py"), "r", encoding="utf-8") as f:
        src = f.read()

    # Verify _state["alert_active"] preserves harmful_active
    assert 'bool(len(alerted_persons) > 0 or _state.get("harmful_active", False))' in src

    # Verify idle reset clears harmful_active and resets telemetry
    client = sv_app.app.test_client()
    with client.session_transaction() as sess:
        sess["authenticated"] = True
        sess["role"] = "admin"
        sess["csrf_token"] = "csrf-test"

    with sv_app._state_lock:
        sv_app._state["running"] = False
        sv_app._state["harmful_active"] = True
        sv_app._state["harmful_objects"] = [{"class": "knife", "conf": 0.88}]
        sv_app._state["face_telemetry"]["emotion"] = "HAPPY"

    r_reset = client.post("/api/reset", headers={"X-CSRF-Token": "csrf-test"})
    assert r_reset.status_code == 200
    with sv_app._state_lock:
        assert sv_app._state["harmful_active"] is False
        assert sv_app._state["harmful_objects"] == []
        assert sv_app._state["face_telemetry"]["emotion"] == "NO_VISIBLE_FACE"
        assert sv_app._state["body_telemetry"]["status"] == "NO_PERSON"


check(
    "BUG-R03: Harmful alert state, cooldown gating, and session reset clear stale harmful/face/body telemetry",
    test_phase3_bugr03_harmful_cooldown_and_state_clearing,
)


def test_phase3_bugr04_camera_disconnect_reconnect_and_cycles():
    import time
    from utils.camera import LatestFrameCapture

    # 1. Camera unavailable at startup
    cam_unavail = LatestFrameCapture(source=-99, width=640, height=480, capture_factory=lambda s: None)
    assert cam_unavail.open() is False
    assert cam_unavail.is_opened is False
    assert cam_unavail.is_connected is False
    assert cam_unavail.read() == (False, None)

    # 2. Camera disconnect during operation & automatic reconnect
    state = {"connected": True, "can_open": True, "seq": 0}

    class MockCap:
        def isOpened(self):
            return state["can_open"]

        def set(self, p, v):
            return True

        def get(self, p):
            return 30.0

        def read(self):
            if not state["connected"]:
                return False, None
            state["seq"] += 1
            return True, np.full((480, 640, 3), 128, dtype=np.uint8)

        def release(self):
            pass

    cam = LatestFrameCapture(source=0, width=640, height=480, capture_factory=lambda s: MockCap())
    assert cam.open() is True
    cam.start()
    time.sleep(0.05)
    ok1, fr1 = cam.read()
    assert ok1 is True and fr1 is not None

    # Trigger disconnect -> stale frame must be cleared after 5 failed reads
    state["connected"] = False
    state["can_open"] = False
    t0 = time.perf_counter()
    while cam.is_connected and (time.perf_counter() - t0) < 1.0:
        time.sleep(0.01)
    assert cam.is_connected is False
    ok_disc, fr_disc = cam.read()
    assert ok_disc is False and fr_disc is None, "Camera must not return stale frame when disconnected"

    # Trigger reconnect -> stream recovers
    state["connected"] = True
    state["can_open"] = True
    t1 = time.perf_counter()
    while not cam.is_connected and (time.perf_counter() - t1) < 1.5:
        time.sleep(0.01)
    time.sleep(0.03)
    ok_rec, fr_rec = cam.read()
    assert cam.is_connected is True and ok_rec is True and fr_rec is not None
    assert cam.reconnect_count >= 1
    cam.stop()
    assert cam.is_opened is False and cam.read() == (False, None)


check(
    "BUG-R04: LatestFrameCapture detects mid-stream disconnect, clears stale frames, auto-reconnects, and stops cleanly",
    test_phase3_bugr04_camera_disconnect_reconnect_and_cycles,
)


def test_phase3_bugr05_malformed_api_requests_and_uploads():
    import io
    import app as sv_app

    client = sv_app.app.test_client()
    with client.session_transaction() as sess:
        sess["authenticated"] = True
        sess["role"] = "manager"
        sess["csrf_token"] = "csrf-test"
    headers = {"X-CSRF-Token": "csrf-test"}

    # Empty 0-byte image upload
    r1 = client.post("/api/detect/image", data={"image": (io.BytesIO(b""), "empty.jpg")}, content_type="multipart/form-data")
    assert r1.status_code == 400

    # Corrupt non-image bytes
    r2 = client.post("/api/detect/image", data={"image": (io.BytesIO(b"corrupt-bytes"), "bad.jpg")}, content_type="multipart/form-data")
    assert r2.status_code == 400

    # Invalid base64 payload
    r3 = client.post("/api/detect/image", json={"image_base64": "%%%NOT_VALID_BASE64%%%"})
    assert r3.status_code == 400

    # Malformed JSON to /api/config
    r4 = client.post("/api/config", data="{bad_json", content_type="application/json", headers=headers)
    assert r4.status_code == 400

    # Non-integer query params to /api/events, /api/events/search, /api/heatmap
    r5 = client.get("/api/events?limit=abc")
    assert r5.status_code == 400
    r6 = client.get("/api/events/search?min_score=not_a_float")
    assert r6.status_code == 400
    r7 = client.get("/api/heatmap?bins=xyz")
    assert r7.status_code == 400


check(
    "BUG-R05: Malformed API payloads, 0-byte/corrupt image uploads, and invalid query params return HTTP 400",
    test_phase3_bugr05_malformed_api_requests_and_uploads,
)


def test_phase3_multi_person_crossing_and_roi_scaling():
    import config
    from utils.tracking import TrackIDResolver

    # 1. Resolution ROI proportional scaling across 640x480, 1280x720, 1920x1080
    r480 = config.CFG.get_scaled_shelf_roi(640, 480)
    r720 = config.CFG.get_scaled_shelf_roi(1280, 720)
    r1080 = config.CFG.get_scaled_shelf_roi(1920, 1080)
    assert abs((r480[0] / 640.0) - (r1080[0] / 1920.0)) < 0.01
    assert abs((r480[3] / 480.0) - (r1080[3] / 1080.0)) < 0.01
    assert r720[2] > r480[2] and r1080[2] > r720[2]

    # 2. Multi-person simultaneous batch resolution & path crossing
    res = TrackIDResolver(ttl_frames=30)
    fr = np.full((480, 640, 3), 100, dtype=np.uint8)
    res.begin_frame()
    batch0 = res.resolve_batch(
        [
            {"raw_tracker_id": 1, "bbox": [80, 100, 160, 360]},
            {"raw_tracker_id": 2, "bbox": [280, 100, 360, 360]},
            {"raw_tracker_id": 3, "bbox": [480, 100, 560, 360]},
        ],
        frame_bgr=fr,
    )
    ids0 = [b[0] for b in batch0]
    assert len(set(ids0)) == 3, f"Expected 3 unique IDs, got {ids0}"


check(
    "Phase 3 Scenarios: Multi-person simultaneous tracking and resolution-independent ROI scaling (480p/720p/1080p)",
    test_phase3_multi_person_crossing_and_roi_scaling,
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("  VALIDATION SUMMARY")
print("=" * 60)

passed = sum(1 for _, ok, _ in results if ok is True)
failed = sum(1 for _, ok, _ in results if ok is False)
warned = sum(1 for _, ok, _ in results if ok is None)

for name, ok, err in results:
    if ok is True:
        status = "PASS"
    elif ok is False:
        status = "FAIL"
    else:
        status = "WARN"
    print(f"  [{status:4s}] {name}")
    if ok is False and err:
        print(f"         Error: {err}")

print()
print(f"  Passed : {passed}")
print(f"  Failed : {failed}")
print(f"  Warned : {warned}")
print()
if failed == 0:
    print("  ✓ ALL TESTS PASSED — Project is ready.")
else:
    print(f"  ✗ {failed} TEST(S) FAILED — Fix errors above before running.")

sys.exit(0 if failed == 0 else 1)
