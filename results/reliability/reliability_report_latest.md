# SafeVision AI Command Center — Phase 3 Real-World Reliability Audit Report

- **Timestamp:** `2026-10-12T20:20:07+05:00`
- **Project Path:** `E:\New folder (6)\SafeVision`
- **Automated Validation Suite (`validate.py`):** `49 Passed, 0 Failed, 0 Warned` (43 original checks + 6 new Phase 3 reliability regression checks)
- **Real-World Scenario Suite (`SC-01` – `SC-15`):** `15 Passed, 0 Failed, 0 Blocked`
- **Tracking & Evidence Integrity Checks:** `9 Passed, 0 Failed`
- **Raw JSON Telemetry:** `results/reliability/reliability_audit_2026-10-12_202007.json`

---

## 1. Existing Functionality & Regression Verification (`validate.py`)

Command executed:
```powershell
.\venv\Scripts\python.exe validate.py
```

- **Result:** `49 Passed, 0 Failed, 0 Warned` (Exit Code `0`).
- All 43 Phase 2 checks were preserved without removing or weakening any existing assertion.
- 6 new Phase 3 reliability regression checks (`[20] Phase 3 Real-World Reliability & Regression Suite`) were added to `validate.py` and verified.

---

## 2. Real-World Scenario Test Matrix (`SC-01` to `SC-15`)

| ID | Test Name | Test Type | Input / Scenario Description | Expected Behavior | Actual Result | Status | Evidence / Log Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **SC-01** | Empty room with no person | Automated + Real Models | 640×480 empty room frame uploaded to `POST /api/detect/image` | HTTP 200, 0 persons, 0 faces, `face_status="NO_VISIBLE_FACE"`, no fabricated face box | HTTP 200, `total_persons=0`, `total_faces=0`, `face_status="NO_VISIBLE_FACE"` | **PASS** | `HTTP 200, total_persons=0, total_faces=0, face_status=NO_VISIBLE_FACE` |
| **SC-02** | One person facing the camera | Automated + Real FER CNN | 640×480 frame with 1 full-body person (`FULL_BODY` 17 COCO keypoints + face crop) processed through `extract_full_face_with_status`, `predict_crops_batch(enforce_quality=True)`, `estimate_posture_safe`, `update_person_behavior` | Valid face crop extracted, FER quality gate runs, full-body standing posture reported | `track_id=1`, `face_status=VALID`, `visibility=FULL_BODY`, `posture=standing`, FER `UNCERTAIN (30.2%)` | **PASS** | `track_id=1, face_status=VALID, quality_status=UNCERTAIN, fer_emotion=UNCERTAIN (30.2%), visibility=FULL_BODY, posture=standing` |
| **SC-03** | Person turning away or covering their face | Automated | Tracked person (`track_id=1`) with prior emotion turns away (`face_conf=0.05` on head keypoints, no Haar/MediaPipe face) | Track ID preserved, `face_status="NO_VISIBLE_FACE"`, `expression="NO_VISIBLE_FACE"`, `expression_conf=0.0`, `expression_history` cleared | `track_id=1` preserved, `face_status=NO_VISIBLE_FACE`, `expression=NO_VISIBLE_FACE`, `conf=0.0`, `history_len=0` | **PASS** | `track_id=1 preserved, face_status=NO_VISIBLE_FACE, expression=NO_VISIBLE_FACE, conf=0.0, history_len=0` |
| **SC-04** | Person entering and leaving the camera view | Automated | Person enters (`raw_id=10`), stays visible, then leaves frame for `> ttl_frames` (`15 > 10`); later a new person enters with reused `raw_id=10` | Stale track removed from `TrackingManager` and expired in `TrackIDResolver`; new entrant receives fresh stable ID (`2`) | `active_during=1`, `removed_stale=[1]`, `active_after_leave=0`, `expired_sid=1`, `new_entry_sid=2 (status=new)` | **PASS** | `active_during=1, removed_stale=[1], active_after_leave=0, expired_sid=1, new_entry_sid=2 (status=new)` |
| **SC-05** | Multiple people visible simultaneously | Automated + Real Batched FER | 3 simultaneous people at `x=120, 320, 520` processed via `TrackIDResolver.resolve_batch()` and single-pass `predict_crops_batch(crops, enforce_quality=True)` | 3 distinct stable track IDs (`[1, 2, 3]`) assigned 1-to-1; batched FER evaluates all 3 crops in a single pass | `simultaneous_persons=3`, `unique_track_ids=[1, 2, 3]`, 3 batched FER outputs returned | **PASS** | `simultaneous_persons=3, unique_track_ids=[1, 2, 3], batched_fer_results=['UNCERTAIN:UNCERTAIN', 'UNCERTAIN:UNCERTAIN', 'UNCERTAIN:UNCERTAIN']` |
| **SC-06** | People crossing paths | Simulated Trajectory | Person A moves left-to-right while Person B moves right-to-left across 3 frames | Hungarian 1-to-1 assignment maintains stable IDs without swapping | `PersonA IDs=[1, 1, 1] (tracked)`, `PersonB IDs=[2, 2, 2] (tracked)` | **PASS** | `PersonA IDs=[1, 1, 1] (tracked), PersonB IDs=[2, 2, 2] (tracked)` |
| **SC-07** | Temporary person occlusion | Automated | Person `sid=1` occluded for 12 frames (`< ttl_frames=45`), reappears at same position with a new YOLO raw tracker ID (`raw_id=99`) | Re-associated to `sid=1` with `match_status="reidentified"` | `sid_before=1`, `occluded=12 frames`, `sid_after_with_new_raw_id=1`, `match_status=reidentified`, `track_conf=1.00` | **PASS** | `sid_before=1, occluded=12 frames, sid_after_with_new_raw_id=1, match_status=reidentified, track_conf=1.00` |
| **SC-08** | Partial body and out-of-frame pose keypoints | Automated | Person standing close to camera where hips/knees/ankles have `conf=0.0` (out of frame) | `estimate_posture_safe` returns `PARTIAL_UPPER` / `partial_body` and never claims `FULL_BODY` | `visibility_status=PARTIAL_UPPER`, `posture=partial_body` | **PASS** | `visibility_status=PARTIAL_UPPER, posture=partial_body` |
| **SC-09** | Camera unavailable at startup | Automated | `LatestFrameCapture` initialized with a failing capture factory (`isOpened() == False`) | `open()` returns `False`, `is_opened=False`, `is_connected=False`, `read()` returns `(False, None)` without crashing | `open()=False, is_opened=False, is_connected=False, read()=(False, None)` | **PASS** | `open()=False, is_opened=False, is_connected=False, read()=(False, None)` |
| **SC-10** | Camera disconnected during operation | Simulated Fault Injection | Live `LatestFrameCapture` reading valid frames; simulated USB/RTSP disconnect injected (`connected=False`) | After 5 failed reads (~72 ms), `is_connected` transitions to `False` and `read()` returns `(False, None)` instead of serving a stale frozen frame | Disconnect detected in `71.6 ms`, `read_during_disconnect=(False, None)`, `dropped_frames=10` | **PASS** | `initial_read=True, disconnect_detected_in=71.6ms, read_during_disconnect=(False, None), dropped_frames=10` |
| **SC-11** | Camera reconnect after disconnection | Simulated Fault Injection | Disconnected `LatestFrameCapture` has camera restored (`connected=True`) | Automatically recovers within `20.7 ms`, `is_connected=True`, `read()` returns live frame, `reconnect_count=1` | Recovered in `20.7 ms`, `read_after_reconnect=True`, `reconnect_count=1` | **PASS** | `recovered_in=20.7ms, read_after_reconnect=True, reconnect_count=1` |
| **SC-12** | Invalid image upload and malformed API request | Automated | 0-byte upload, corrupt binary upload, invalid base64 JSON to `/api/detect/image`; non-object JSON to `/api/config`; `limit=not_a_number` to `/api/events`; `bins=abc` to `/api/analytics/heatmap` | All 6 malformed requests return HTTP `400` with structured JSON error and never raise HTTP `500` | `empty_upload=400`, `corrupt_upload=400`, `bad_base64=400`, `bad_config_json=400`, `bad_events_limit=400`, `bad_heatmap_bins=400` | **PASS** | `empty_upload=400, corrupt_upload=400, bad_base64=400, bad_config_json=400, bad_events_limit=400, bad_heatmap_bins=400` |
| **SC-13** | Resolution changes and ROI scaling | Automated | Normalized ROI `[0.15625, 0.208333, 0.9375, 0.9375]` resolved at `640×480`, `1280×720`, and `1920×1080` | Exact proportional pixel coordinates returned at every resolution | `640x480=(100, 100, 600, 450)`, `1280x720=(200, 150, 1200, 675)`, `1920x1080=(300, 225, 1800, 1012)` | **PASS** | `640x480=(100, 100, 600, 450), 1280x720=(200, 150, 1200, 675), 1920x1080=(300, 225, 1800, 1012)` |
| **SC-14** | Repeated camera start/stop cycles | Automated | 5 rapid `open() -> start() -> read() -> stop()` cycles on `LatestFrameCapture` | All 5 cycles start and stop cleanly with no leaked threads; post-stop `is_opened=False`, `read()=(False, None)` | 5 cycles completed cleanly; `post-stop is_opened=False`, `post-stop read=(False, None)` | **PASS** | `5 rapid open/start/read/stop cycles completed cleanly; post-stop is_opened=False, post-stop read=(False, None)` |
| **SC-15** | Repeated harmful-object detections and alert cooldown | Automated | 8 consecutive harmful-object detections across timestamps `[1000.0, 1001.0, 1002.5, 1005.9, 1006.1, 1008.0, 1011.9, 1012.5]` with `HARMFUL_ALERT_COOLDOWN=6.0s` | Alerts fire only at `1000.0`, `1006.1`, `1012.5`; all 5 intermediate detections within cooldown window are suppressed | `fired_at=[1000.0, 1006.1, 1012.5]`, `suppressed=5 intermediate frames` | **PASS** | `harmful_cooldown=6.0s (fired_at=[1000.0, 1006.1, 1012.5], suppressed=5 intermediate frames)` |

---

## 3. Tracking & Evidence Verification Matrix

| Check ID | Requirement | Status | Verified Result |
| :--- | :--- | :--- | :--- |
| **TE-01** | Track IDs remain stable during short occlusions | **PASS** | `ID 1 -> 1 across 10-frame occlusion (reidentified, conf=1.00)` |
| **TE-02** | Tracking confidence is not confused with biometric identity | **PASS** | `_person_to_dict()` exposes anonymous session `id`, `match_status`, `reid_confidence`; zero biometric identity fields (`name`, `identity`, `biometric_id` absent) |
| **TE-03** | Lost tracks expire correctly | **PASS** | `Track #1 expired after TTL; reused raw_id=5 assigned fresh Track #2` |
| **TE-04** | Missing face does not preserve stale emotion telemetry | **PASS** | `face_status=NO_VISIBLE_FACE, expression=NO_VISIBLE_FACE, conf=0.0, history_len=0` |
| **TE-05** | Low-quality emotion predictions are not added to valid expression history | **PASS** | `blank_crop=LOW_QUALITY:UNCERTAIN, tiny_crop=FACE_TOO_SMALL:FACE_TOO_SMALL` |
| **TE-06** | Facial emotion is **NOT** treated as evidence of harmful/suspicious intent | **PASS** | `FEAR suspicion_score=0.0 (components={}), ANGRY suspicion_score=0.0 (components={})` |
| **TE-07** | Missing models never appear as successfully loaded | **PASS** | `weapon_detector loaded=False, status=Not Loaded, firearms_supported=False` |
| **TE-08** | No-face images never receive fabricated face boxes | **PASS** | `extract_full_face_with_status on landscape -> crop=None, box=None, status=NO_VISIBLE_FACE` |
| **TE-09** | Detection timestamps and evidence correspond to actual frame & deduplicate within cooldown | **PASS** | `First alert saved=alert_2026-10-12_20-19-46_ID-42.jpg, immediate duplicate call returned=None` |

---

## 4. CPU Performance Benchmark at 640×480

### Hardware & Execution Environment
- **CPU:** Intel Core i5-7300U (`Intel64 Family 6 Model 142 Stepping 9, GenuineIntel`, 2 physical cores / 4 logical threads)
- **RAM:** 7.86 GB System RAM
- **OS:** Windows 10 (`10.0.19045`)
- **Runtime:** Python `3.14.2`, PyTorch `2.14.0+cpu`, OpenCV `5.0.0`
- **Active Models:** `yolo11n.pt` (Object Detection), `yolo11n-pose.pt` (Pose Estimation), `models/best_model.pt` (`CompactFERNet` Emotion CNN, `enforce_quality=True`)
- **Resolution:** `640×480` (YOLO inference `imgsz=416` in benchmark loop; default config `IMGSZ=320`)

### Measured Benchmark Table

| Workload (640×480 on CPU) | Warm-up / Measured Frames | Duration (s) | Average FPS | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | YOLO Det Mean (ms) | YOLO Pose Mean (ms) | Tracking + FER Mean (ms) | Behavior + HUD Mean (ms) | Process CPU (%) | Process RSS RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0-Person Empty Room** | 5 / 30 | 4.130s | **7.26 FPS** | 137.66 ms | **128.95 ms** | **156.19 ms** | 63.01 ms | 72.37 ms | 0.01 ms | 2.07 ms | 238.6% | 496.2 MB |
| **1-Person Facing Camera** | 5 / 30 | 4.389s | **6.83 FPS** | 146.29 ms | **124.03 ms** | **317.16 ms** | 59.10 ms | 77.11 ms | 7.05 ms | 2.85 ms | 246.4% | 496.3 MB |
| **3-Persons Simultaneous** | 5 / 30 | 4.237s | **7.08 FPS** | 141.20 ms | **137.09 ms** | **183.16 ms** | 58.19 ms | 63.60 ms | 15.05 ms | 4.18 ms | 269.1% | 496.8 MB |
| **Live Physical Webcam (`CAMERA_ID=0`)** | 3 / 20 | 2.572s | **7.78 FPS** | 128.58 ms | **123.74 ms** | **165.58 ms** | 62.20 ms | 61.51 ms | 0.08 ms | 3.75 ms | 288.7% | 509.0 MB |

*Note on Live Webcam Frame Skips (`LatestFrameCapture`):* During the 2.572-second live webcam benchmark, the physical camera (`CAMERA_ID=0`) produced frames at ~30 FPS while the CPU inference loop consumed frames at `7.78 FPS`. `LatestFrameCapture` intentionally discarded `74` intermediate unconsumed camera frames (`reconnect_count = 0`) so that every inference pass operated on the freshest real-time camera frame with zero queue backlog.

### Bottleneck Analysis
1. **Primary Bottleneck — Dual YOLO Forward Passes (`~88% – 97%` of frame time):** Running `yolo11n.pt` (~58–63 ms) and `yolo11n-pose.pt` (~61–77 ms) sequentially on a 2-core / 4-thread CPU accounts for `~120–136 ms` per frame when both models execute on the same frame. In `app.py`, `FRAME_SKIP=2` and `DETECT_EVERY_N_POSE=2` mitigate this during live streaming by running object detection on alternating pose frames.
2. **Secondary Stage — Batched Face Extraction & `CompactFERNet` (`~7.05 ms` for 1 person, `~15.05 ms` for 3 persons):** Batched PyTorch CNN inference scales well (`~5 ms` per face crop including Haar/keypoint extraction and quality gating).
3. **Lightweight Stage — Behavior Scoring & HUD Rendering (`~2.07 – 4.18 ms`):** Negligible CPU overhead (`< 3%` of total frame latency).

---

## 5. Bugs Discovered and Fixed in Phase 3

1. **`BUG-R01` (`utils/tracking.py`) — Expired Track ID Resurrection in `TrackIDResolver`:**
   - **Root Cause:** `TrackIDResolver.begin_frame()` deleted expired stable IDs from `self._recent` after `ttl_frames`, but left stale `raw_tracker_id -> stable_id` mappings inside `self._tracker_to_stable`. When YOLO's tracker later reused an old `raw_tracker_id`, `resolve_with_info()` and `resolve_batch()` resurrected the expired `stable_id`.
   - **Fix:** Purged stale `raw_id` mappings from `self._tracker_to_stable` in `begin_frame()` when a track expires, and guarded `resolve_with_info()` / `resolve_batch()` to require `sid in self._recent`.
2. **`BUG-R02` (`utils/behavior.py`) — Facial Emotion Used in Suspicion Score Calculation:**
   - **Root Cause:** `compute_suspicion_score()` added `+0.12` (`facial_fear`), `+0.10` (`facial_agitation`), and `-0.12` (`customer_smile`) to the behavioral suspicion score based on `person.expression`, violating the rule that facial emotion must never be treated as evidence of harmful or suspicious intent.
   - **Fix:** Removed all emotion-based score modifiers from `compute_suspicion_score()`. Suspicion scoring now depends strictly on physical shelf/wrist/object behavior.
3. **`BUG-R03` (`app.py`) — Harmful Object Alert Cooldown Bypass & Sticky State:**
   - **Root Cause:** In `_detection_worker()`, `_emit_notification("error", ...)` and `send_telegram_message(...)` were outside `if fire_alert:`, causing toast notifications and Telegram messages to fire on every frame during a harmful-object detection. Furthermore, `_state["harmful_active"]` and `_state["harmful_objects"]` were never cleared when `valid_harmful` became empty.
   - **Fix:** Moved `_emit_notification` and `send_telegram_message` inside `if fire_alert:`, added `else:` branches to clear `_state["harmful_active"] = False` and `_state["harmful_objects"] = []` when no harmful objects are present, and updated `_state["alert_active"]` to reflect `bool(len(alerted_persons) > 0 or _state.get("harmful_active", False))`.
4. **`BUG-R04` (`utils/camera.py`, `app.py`) — Stale Frozen Frame on Camera Disconnect & Worker Stop Telemetry Leak:**
   - **Root Cause:** `LatestFrameCapture.read()` returned the last cached `_frame` indefinitely even when the camera was unplugged (`_fail_count` climbing forever), so `_detection_worker()` kept running inference on a frozen frame. Also, stopping the worker left the last frame's persons/faces/body telemetry inside `_state`.
   - **Fix:** Updated `LatestFrameCapture` to track `is_connected`, `dropped_frames`, `reconnect_count`, and clear `_frame = None` after 5 consecutive failed reads (`~72 ms`) so `read()` returns `(False, None)`. Updated `_detection_worker()` to set `camera_connected = False` / `system_status = "CAMERA_DISCONNECTED"` and clear stale person/face/body telemetry during disconnect and in the `finally:` block on stop, and synchronized `_detection_thread.join()` in `api_start()` / `api_stop()`.
5. **`BUG-R05` (`app.py`) — Unhandled `ValueError`/`TypeError` (HTTP 500) on Malformed API Inputs:**
   - **Root Cause:** `/api/events?limit=abc`, `/api/events/search?min_score=xyz`, `/api/analytics/heatmap?bins=bad` raised unhandled `ValueError` (HTTP 500); `/api/config` with a JSON list/primitive raised `AttributeError`/`TypeError` (HTTP 500); `/api/detect/image` with a 0-byte file returned HTTP 500.
   - **Fix:** Added defensive input validation returning structured HTTP `400` JSON responses across all affected endpoints.

---

## 6. Remaining Known Limitations & Manual Verification Notes

1. **Physical Multi-Person Live Camera Walkthroughs (Manual Verification Required):**
   - While `CAMERA_ID=0` was benchmarked live (`7.78 FPS`) and multi-person crossing (`SC-05`, `SC-06`), occlusion (`SC-07`), and face turn-away (`SC-03`) were tested via deterministic frame/trajectory fixtures, physical human walk-throughs in front of the webcam (2+ people physically crossing paths, physical hand-to-shelf occlusion, physical USB cable unplug/replug) require a human operator in the room.
2. **Firearm Detection Not Active (`weapon_model.pt` Absent):**
   - `models/weapon_model.pt` is not installed. The application honestly reports `weapon_detector.loaded = False` and `firearms_supported = False` via `/api/model/status`, while knife/scissors/baseball-bat detection remains active via `yolo11n.pt`.
3. **2-Core CPU Throughput Ceiling (`~6.8 – 7.8 FPS`):**
   - On the Intel Core i5-7300U (2C/4T) CPU without GPU/OpenVINO/ONNX acceleration, full dual-YOLO + FER inference runs at `~6.8–7.8 FPS` (`~124–137 ms` median latency).
