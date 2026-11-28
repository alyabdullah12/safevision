"""
utils/face_detector.py — Anthropometric Full-Face Extractor & Landmark Engine.

Provides robust, full-face bounding box extraction capturing forehead, eyes,
nose, mouth, and chin/jawline from pose keypoints and upper-body crops.
Includes:
  1. Anatomical anthropometric geometric projection based on inter-ocular distance.
  2. Haar cascade micro-scan fallback for crop refinement.
  3. Exponential Moving Average (EMA) coordinate smoothing to eliminate box jitter.
  4. 5-point facial landmark generation for visualization.
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# Load Haar cascade once (built into OpenCV, zero external weight download)
_HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
if os.path.exists(_HAAR_PATH):
    try:
        _FACE_CASCADE = cv2.CascadeClassifier(_HAAR_PATH)
    except Exception:
        _FACE_CASCADE = None


class FaceTrackerSmoother:
    """Maintains Exponential Moving Average (EMA) smoothed face bounding boxes per track ID."""

    def __init__(self, alpha: float = 0.70, max_hold_frames: int = 3):
        self.alpha = alpha
        self.max_hold_frames = max_hold_frames
        self._history: Dict[int, List[float]] = {}
        self._missing_frames: Dict[int, int] = {}

    def smooth(self, track_id: int, bbox: List[int]) -> List[int]:
        self._missing_frames[track_id] = 0
        if track_id not in self._history:
            self._history[track_id] = [float(v) for v in bbox]
            return bbox

        prev = self._history[track_id]
        smoothed = [
            self.alpha * float(cur) + (1.0 - self.alpha) * prev[i]
            for i, cur in enumerate(bbox)
        ]
        self._history[track_id] = smoothed
        return [int(round(v)) for v in smoothed]

    def get_last(self, track_id: int) -> Optional[List[int]]:
        if track_id in self._history:
            miss = self._missing_frames.get(track_id, 0) + 1
            self._missing_frames[track_id] = miss
            if miss <= self.max_hold_frames:
                return [int(round(v)) for v in self._history[track_id]]
            else:
                self._history.pop(track_id, None)
                self._missing_frames.pop(track_id, None)
        return None

    def remove_stale(self, active_ids: set) -> None:
        stale = [tid for tid in self._history if tid not in active_ids]
        for tid in stale:
            self._history.pop(tid, None)
            self._missing_frames.pop(tid, None)


# Global smoother instance
_SMOOTHER = FaceTrackerSmoother(alpha=0.70, max_hold_frames=3)


def extract_full_face_with_status(
    frame_bgr: np.ndarray,
    keypoints: Optional[np.ndarray],
    person_bbox: Optional[List[float]],
    track_id: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], Optional[List[int]], List[Tuple[int, int]], bool, str]:
    """
    Extracts a complete full-face crop with explicit quality/visibility status.

    Returns:
        face_crop: BGR image crop of the face (or None if invalid)
        face_bbox: [fx1, fy1, fx2, fy2] in frame coordinates
        landmarks: List of (x, y) coordinates
        is_valid: Boolean indicating high confidence face extraction
        face_status: 'VALID', 'FACE_TOO_SMALL', 'LOW_QUALITY', or 'NO_VISIBLE_FACE'
    """
    if frame_bgr is None or frame_bgr.size == 0 or person_bbox is None:
        return None, None, [], False, "NO_VISIBLE_FACE"

    h_img, w_img = frame_bgr.shape[:2]
    bx1, by1, bx2, by2 = [int(v) for v in person_bbox]
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)

    # 1. Parse head keypoints (COCO 17: 0=Nose, 1=LEye, 2=REye, 3=LEar, 4=REar)
    head_kps: Dict[int, Tuple[float, float, float]] = {}
    has_pose_array = keypoints is not None and len(keypoints) >= 5
    if has_pose_array:
        for kidx in range(5):
            kp = keypoints[kidx]
            if len(kp) >= 3:
                x, y, c = float(kp[0]), float(kp[1]), float(kp[2])
                if c >= 0.20 and x > 0 and y > 0:
                    head_kps[kidx] = (x, y, c)
            elif len(kp) == 2:
                x, y = float(kp[0]), float(kp[1])
                if x > 0 and y > 0:
                    head_kps[kidx] = (x, y, 0.5)

    has_nose = 0 in head_kps
    has_leye = 1 in head_kps
    has_reye = 2 in head_kps
    has_lear = 3 in head_kps
    has_rear = 4 in head_kps

    fx1, fy1, fx2, fy2 = 0, 0, 0, 0
    landmarks: List[Tuple[int, int]] = []
    found_geometry = False

    # ── Strategy A: Anthropometric Anatomical Projection ─────────────────────
    if has_leye and has_reye:
        lx, ly, _ = head_kps[1]
        rx, ry, _ = head_kps[2]
        d_eye = math.hypot(rx - lx, ry - ly)
        d_eye = max(15.0, d_eye)

        eye_cx = (lx + rx) / 2.0
        eye_cy = (ly + ry) / 2.0

        if has_nose:
            nx, ny, _ = head_kps[0]
            center_x = (eye_cx + nx) / 2.0
        else:
            center_x = eye_cx
            ny = eye_cy + 0.40 * d_eye

        top_y = eye_cy - 0.95 * d_eye
        bottom_y = ny + 1.35 * d_eye
        left_x = center_x - 1.25 * d_eye
        right_x = center_x + 1.25 * d_eye

        fx1 = int(max(0, left_x))
        fy1 = int(max(0, top_y))
        fx2 = int(min(w_img, right_x))
        fy2 = int(min(h_img, bottom_y))

        m_left_x = int(lx + 0.05 * d_eye)
        m_right_x = int(rx - 0.05 * d_eye)
        m_y = int(ny + 0.55 * d_eye)
        landmarks = [
            (int(lx), int(ly)),
            (int(rx), int(ry)),
            (int(head_kps[0][0]) if has_nose else int(eye_cx), int(ny)),
            (m_left_x, m_y),
            (m_right_x, m_y),
        ]
        found_geometry = True

    elif has_nose and (has_leye or has_reye):
        nx, ny, _ = head_kps[0]
        if has_leye:
            ex, ey, _ = head_kps[1]
            d_half = math.hypot(nx - ex, ny - ey)
        else:
            ex, ey, _ = head_kps[2]
            d_half = math.hypot(nx - ex, ny - ey)
        d_eye = max(18.0, d_half * 1.8)

        top_y = ny - 1.25 * d_eye
        bottom_y = ny + 1.35 * d_eye
        left_x = nx - 1.25 * d_eye
        right_x = nx + 1.25 * d_eye

        fx1 = int(max(0, left_x))
        fy1 = int(max(0, top_y))
        fx2 = int(min(w_img, right_x))
        fy2 = int(min(h_img, bottom_y))

        landmarks = [
            (int(ex), int(ey)),
            (int(nx), int(ny)),
            (int(nx - 0.3 * d_eye), int(ny + 0.55 * d_eye)),
            (int(nx + 0.3 * d_eye), int(ny + 0.55 * d_eye)),
        ]
        found_geometry = True

    elif (has_leye or has_reye) and (has_lear or has_rear):
        eye_idx = 1 if has_leye else 2
        ear_idx = 3 if has_lear else 4
        ex, ey, _ = head_kps[eye_idx]
        er_x, er_y, _ = head_kps[ear_idx]
        d_profile = math.hypot(ex - er_x, ey - er_y)
        d_eye = max(18.0, d_profile * 1.1)

        forward_dir = 1.0 if ex > er_x else -1.0
        center_x = ex + forward_dir * 0.3 * d_eye
        center_y = ey + 0.3 * d_eye

        fx1 = int(max(0, center_x - 1.1 * d_eye))
        fy1 = int(max(0, center_y - 1.2 * d_eye))
        fx2 = int(min(w_img, center_x + 1.1 * d_eye))
        fy2 = int(min(h_img, center_y + 1.2 * d_eye))
        landmarks = [(int(ex), int(ey)), (int(er_x), int(er_y))]
        found_geometry = True

    # ── Strategy B: Haar Cascade Scan & Strict Head-Keypoint Verification ────
    if not found_geometry or (fx2 - fx1) < 20 or (fy2 - fy1) < 20:
        head_y1 = max(0, by1)
        # If pose keypoints exist, search upper 38% of person bbox; if keypoints is None
        # (e.g. close-up portrait photo), search the full provided bounding box.
        head_y2 = min(h_img, by1 + int(bh * 0.38)) if has_pose_array else min(h_img, by2)
        head_x1 = max(0, bx1)
        head_x2 = min(w_img, bx2)

        haar_matched = False
        if _FACE_CASCADE is not None and (head_y2 - head_y1) > 30 and (head_x2 - head_x1) > 30:
            crop_search = frame_bgr[head_y1:head_y2, head_x1:head_x2]
            try:
                gray_crop = cv2.cvtColor(crop_search, cv2.COLOR_BGR2GRAY)
                min_neigh = 3 if has_pose_array else 5
                faces = _FACE_CASCADE.detectMultiScale(
                    gray_crop, scaleFactor=1.1, minNeighbors=min_neigh, minSize=(28, 28)
                )
                if len(faces) > 0:
                    hf_x, hf_y, hf_w, hf_h = max(faces, key=lambda f: f[2] * f[3])
                    pad_w = int(hf_w * 0.15)
                    pad_h = int(hf_h * 0.20)
                    fx1 = int(max(0, head_x1 + hf_x - pad_w))
                    fy1 = int(max(0, head_y1 + hf_y - pad_h))
                    fx2 = int(min(w_img, head_x1 + hf_x + hf_w + pad_w))
                    fy2 = int(min(h_img, head_y1 + hf_y + hf_h + pad_h))
                    haar_matched = True
                    found_geometry = True
            except Exception:
                haar_matched = False

        if not haar_matched:
            # STRICT ANTI-FABRICATION RULE:
            # If Haar cascade did not detect a face and no reliable frontal head keypoints
            # (nose or eyes) are present, NEVER fabricate a face box from the top of the
            # person or image bounding box!
            if len(head_kps) == 0 or not (has_nose or has_leye or has_reye):
                return None, None, [], False, "NO_VISIBLE_FACE"

            # Check short-term temporal hold (max 3 frames) only when frontal head keypoint exists
            last_fb = _SMOOTHER.get_last(track_id) if track_id is not None else None
            if last_fb is not None and len(last_fb) == 4:
                l_w = max(28, last_fb[2] - last_fb[0])
                l_h = max(28, last_fb[3] - last_fb[1])
                anchor_x, anchor_y, _ = head_kps.get(0) or head_kps.get(1) or head_kps.get(2)
                fx1 = int(max(0, anchor_x - l_w // 2))
                fy1 = int(max(0, anchor_y - l_h // 2))
                fx2 = int(min(w_img, anchor_x + l_w // 2))
                fy2 = int(min(h_img, anchor_y + l_h // 2))
            elif has_nose and head_kps[0][2] >= 0.35:
                # High-confidence nose keypoint with ear/head scale
                nx, ny, _ = head_kps[0]
                d_est = max(24.0, min(bw * 0.22, bh * 0.14))
                fx1 = int(max(0, nx - 1.15 * d_est))
                fy1 = int(max(0, ny - 1.15 * d_est))
                fx2 = int(min(w_img, nx + 1.15 * d_est))
                fy2 = int(min(h_img, ny + 1.15 * d_est))
            else:
                return None, None, [], False, "NO_VISIBLE_FACE"

    # Validate dimensions (minimum 28x28 for reliable emotion recognition)
    fw = fx2 - fx1
    fh = fy2 - fy1
    if fw < 20 or fh < 20:
        return None, None, [], False, "FACE_TOO_SMALL"

    # Temporal EMA smoothing to eliminate video jitter
    raw_face_bbox = [fx1, fy1, fx2, fy2]
    if track_id is not None:
        smooth_bbox = _SMOOTHER.smooth(track_id, raw_face_bbox)
        smooth_bbox[0] = max(0, min(w_img - 1, smooth_bbox[0]))
        smooth_bbox[1] = max(0, min(h_img - 1, smooth_bbox[1]))
        smooth_bbox[2] = max(smooth_bbox[0] + 10, min(w_img, smooth_bbox[2]))
        smooth_bbox[3] = max(smooth_bbox[1] + 10, min(h_img, smooth_bbox[3]))
        face_bbox = smooth_bbox
    else:
        face_bbox = raw_face_bbox

    face_crop = frame_bgr[face_bbox[1] : face_bbox[3], face_bbox[0] : face_bbox[2]]
    if face_crop is None or face_crop.size == 0:
        return None, None, [], False, "NO_VISIBLE_FACE"

    ch, cw = face_crop.shape[:2]
    if cw < 28 or ch < 28:
        return face_crop, face_bbox, landmarks, False, "FACE_TOO_SMALL"

    # Check Laplacian blur variance on the extracted crop
    try:
        gray_fc = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        lap_var = float(cv2.Laplacian(gray_fc, cv2.CV_64F).var())
        if lap_var < 12.0:
            return face_crop, face_bbox, landmarks, True, "LOW_QUALITY"
    except Exception:
        pass

    return face_crop, face_bbox, landmarks, True, "VALID"


def extract_full_face(
    frame_bgr: np.ndarray,
    keypoints: Optional[np.ndarray],
    person_bbox: Optional[List[float]],
    track_id: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], Optional[List[int]], List[Tuple[int, int]], bool]:
    """
    Backward-compatible 4-tuple wrapper around extract_full_face_with_status.
    """
    face_crop, face_bbox, landmarks, is_valid, _ = extract_full_face_with_status(
        frame_bgr, keypoints, person_bbox, track_id=track_id
    )
    if not is_valid:
        return None, None, [], False
    return face_crop, face_bbox, landmarks, True
