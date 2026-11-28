"""
utils/pose.py — YOLO Pose keypoint extraction helpers.

COCO keypoint indices (17 keypoints):
    0  Nose
    1  Left Eye       2  Right Eye
    3  Left Ear       4  Right Ear
    5  Left Shoulder  6  Right Shoulder
    7  Left Elbow     8  Right Elbow
    9  Left Wrist    10  Right Wrist
   11  Left Hip      12  Right Hip
   13  Left Knee     14  Right Knee
   15  Left Ankle    16  Right Ankle
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np

# COCO keypoint index constants
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

# Skeleton edges for drawing (pairs of keypoint indices)
SKELETON_EDGES = [
    (KP_NOSE, KP_LEFT_EYE),
    (KP_NOSE, KP_RIGHT_EYE),
    (KP_LEFT_EYE, KP_LEFT_EAR),
    (KP_RIGHT_EYE, KP_RIGHT_EAR),
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
]

# Minimum confidence for a keypoint to be considered valid
KP_CONF_THRESHOLD = 0.3


def _get_keypoint(
    keypoints: Optional[np.ndarray],
    index: int,
    conf_threshold: float = KP_CONF_THRESHOLD,
) -> Optional[Tuple[int, int]]:
    """
    Safely extract a single keypoint (x, y) from the keypoints array.

    Args:
        keypoints: Array of shape (N, 3) where each row is [x, y, confidence],
                   or (N, 2) without confidence. May also be None.
        index:     COCO keypoint index.
        conf_threshold: Minimum confidence to accept.

    Returns:
        (x, y) as integers, or None if the keypoint is missing / low-confidence.
    """
    if keypoints is None:
        return None
    try:
        kp = np.array(keypoints)
        if kp.ndim != 2 or kp.shape[0] <= index:
            return None

        x, y = float(kp[index, 0]), float(kp[index, 1])

        # Check confidence if available
        if kp.shape[1] >= 3:
            conf = float(kp[index, 2])
            if conf < conf_threshold:
                return None

        # Reject zero / negative coordinates (undetected keypoint)
        if x <= 0 or y <= 0:
            return None

        return int(x), int(y)
    except (IndexError, TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_wrist_position(
    keypoints: Optional[np.ndarray],
    side: str = "left",
) -> Optional[Tuple[int, int]]:
    """Return (x, y) of the requested wrist, or None."""
    idx = KP_LEFT_WRIST if side.lower() == "left" else KP_RIGHT_WRIST
    return _get_keypoint(keypoints, idx)


def get_shoulder_position(
    keypoints: Optional[np.ndarray],
    side: str = "left",
) -> Optional[Tuple[int, int]]:
    """Return (x, y) of the requested shoulder, or None."""
    idx = KP_LEFT_SHOULDER if side.lower() == "left" else KP_RIGHT_SHOULDER
    return _get_keypoint(keypoints, idx)


def get_hip_position(
    keypoints: Optional[np.ndarray],
    side: str = "left",
) -> Optional[Tuple[int, int]]:
    """Return (x, y) of the requested hip, or None."""
    idx = KP_LEFT_HIP if side.lower() == "left" else KP_RIGHT_HIP
    return _get_keypoint(keypoints, idx)


def get_person_center(keypoints: Optional[np.ndarray]) -> Optional[Tuple[int, int]]:
    """
    Estimate the person's center from hip midpoint, then shoulder midpoint
    as a fallback, then nose as a last resort.
    """
    lh = get_hip_position(keypoints, "left")
    rh = get_hip_position(keypoints, "right")
    if lh and rh:
        return (lh[0] + rh[0]) // 2, (lh[1] + rh[1]) // 2

    ls = get_shoulder_position(keypoints, "left")
    rs = get_shoulder_position(keypoints, "right")
    if ls and rs:
        return (ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2

    nose = _get_keypoint(keypoints, KP_NOSE)
    return nose


def get_bbox_center(bbox: Optional[list]) -> Optional[Tuple[int, int]]:
    """
    Return the center of a bounding box [x1, y1, x2, y2].
    Returns None if bbox is None or malformed.
    """
    if bbox is None:
        return None
    try:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        return int((x1 + x2) / 2), int((y1 + y2) / 2)
    except (IndexError, TypeError, ValueError):
        return None


def get_all_wrists(
    keypoints: Optional[np.ndarray],
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Return (left_wrist, right_wrist). Either may be None."""
    return get_wrist_position(keypoints, "left"), get_wrist_position(keypoints, "right")


def assess_body_visibility(
    keypoints: Optional[np.ndarray],
    bbox: Optional[list] = None,
    person_bbox: Optional[list] = None,
    frame_shape: Optional[tuple] = None,
    conf_threshold: float = 0.25,
) -> dict:
    """
    Inspect 17 COCO keypoints to determine whether the full body or only a
    partial body (e.g., upper torso only, lower legs only) is visible.

    Prevents confident 'Standing', 'Walking', or 'Sitting' claims when
    essential lower-body or torso keypoints were never captured by the camera.
    """
    info = {
        "has_head": False,
        "has_shoulders": False,
        "has_wrists": False,
        "has_hips": False,
        "has_knees": False,
        "has_ankles": False,
        "visible_count": 0,
        "visibility_state": "PARTIAL_BODY",
        "visibility_status": "PARTIAL_BODY",
        "status": "PARTIAL_BODY",
        "is_full_body": False,
        "is_partial_body": True,
    }
    if keypoints is None:
        return info
    try:
        kp = np.array(keypoints)
        if kp.ndim != 2 or kp.shape[0] < 17:
            return info

        h_bound, w_bound = None, None
        if frame_shape is not None and len(frame_shape) >= 2:
            h_bound, w_bound = int(frame_shape[0]), int(frame_shape[1])

        def _vis(idx: int) -> bool:
            pt = _get_keypoint(kp, idx, conf_threshold=conf_threshold)
            if pt is None:
                return False
            if w_bound is not None and h_bound is not None:
                if pt[0] <= 0 or pt[1] <= 0 or pt[0] >= w_bound or pt[1] >= h_bound:
                    return False
            return True

        vis_flags = [_vis(i) for i in range(17)]
        info["visible_count"] = int(sum(vis_flags))
        info["has_head"] = any(vis_flags[0:5])
        info["has_shoulders"] = vis_flags[KP_LEFT_SHOULDER] or vis_flags[KP_RIGHT_SHOULDER]
        info["has_wrists"] = vis_flags[KP_LEFT_WRIST] or vis_flags[KP_RIGHT_WRIST]
        info["has_hips"] = vis_flags[KP_LEFT_HIP] or vis_flags[KP_RIGHT_HIP]
        info["has_knees"] = vis_flags[KP_LEFT_KNEE] or vis_flags[KP_RIGHT_KNEE]
        info["has_ankles"] = vis_flags[KP_LEFT_ANKLE] or vis_flags[KP_RIGHT_ANKLE]

        if info["has_shoulders"] and info["has_hips"] and (info["has_knees"] or info["has_ankles"]):
            state = "FULL_BODY"
            info["is_full_body"] = True
            info["is_partial_body"] = False
        elif (info["has_head"] or info["has_shoulders"]) and not (info["has_knees"] or info["has_ankles"]):
            state = "PARTIAL_UPPER"
        elif (info["has_hips"] or info["has_knees"] or info["has_ankles"]) and not (info["has_head"] or info["has_shoulders"]):
            state = "PARTIAL_LOWER"
        else:
            state = "PARTIAL_BODY"
        info["visibility_state"] = state
        info["visibility_status"] = state
        info["status"] = state
        return info
    except Exception:
        return info


def estimate_posture_safe(
    keypoints: Optional[np.ndarray],
    bbox: Optional[list] = None,
    person_bbox: Optional[list] = None,
    frame_shape: Optional[tuple] = None,
    speed_px_s: float = 0.0,
    conf_threshold: float = 0.25,
) -> Tuple[str, dict]:
    """
    Estimate posture ('standing', 'sitting', 'reaching', 'lying', or 'partial_body')
    along with visibility metadata only when the required anatomical keypoints are visible.
    """
    active_bbox = bbox if bbox is not None else person_bbox
    vis = assess_body_visibility(
        keypoints,
        bbox=active_bbox,
        frame_shape=frame_shape,
        conf_threshold=conf_threshold,
    )
    if keypoints is None or vis["visible_count"] < 3:
        return "partial_body", vis

    try:
        kp = np.array(keypoints)
        ls = _get_keypoint(kp, KP_LEFT_SHOULDER, conf_threshold)
        rs = _get_keypoint(kp, KP_RIGHT_SHOULDER, conf_threshold)
        lw = _get_keypoint(kp, KP_LEFT_WRIST, conf_threshold)
        rw = _get_keypoint(kp, KP_RIGHT_WRIST, conf_threshold)
        lh = _get_keypoint(kp, KP_LEFT_HIP, conf_threshold)
        rh = _get_keypoint(kp, KP_RIGHT_HIP, conf_threshold)
        lk = _get_keypoint(kp, KP_LEFT_KNEE, conf_threshold)
        rk = _get_keypoint(kp, KP_RIGHT_KNEE, conf_threshold)
        la = _get_keypoint(kp, KP_LEFT_ANKLE, conf_threshold)
        ra = _get_keypoint(kp, KP_RIGHT_ANKLE, conf_threshold)

        # Reaching check only requires visible shoulder + wrist on the same side
        if (lw and ls and lw[1] < ls[1] - 10) or (rw and rs and rw[1] < rs[1] - 10):
            return "reaching", vis

        # Standing vs Sitting requires at least hips AND knees to be visible
        if not (vis["has_hips"] and vis["has_knees"]):
            return "partial_body", vis

        hip_y = float((lh[1] if lh else rh[1]) if not (lh and rh) else (lh[1] + rh[1]) / 2.0)
        knee_y = float((lk[1] if lk else rk[1]) if not (lk and rk) else (lk[1] + rk[1]) / 2.0)
        thigh_dy = knee_y - hip_y

        if vis["has_shoulders"]:
            sh_y = float((ls[1] if ls else rs[1]) if not (ls and rs) else (ls[1] + rs[1]) / 2.0)
            sh_x = float((ls[0] if ls else rs[0]) if not (ls and rs) else (ls[0] + rs[0]) / 2.0)
            hip_x = float((lh[0] if lh else rh[0]) if not (lh and rh) else (lh[0] + rh[0]) / 2.0)
            torso_dy = abs(hip_y - sh_y)
            torso_dx = abs(hip_x - sh_x)
            if torso_dx > torso_dy * 1.35:
                return "lying", vis

        if vis["has_ankles"]:
            ankle_y = float((la[1] if la else ra[1]) if not (la and ra) else (la[1] + ra[1]) / 2.0)
            shin_dy = max(1.0, ankle_y - knee_y)
            if thigh_dy < 0.50 * shin_dy:
                return "sitting", vis
        elif vis["has_shoulders"]:
            sh_y = float((ls[1] if ls else rs[1]) if not (ls and rs) else (ls[1] + rs[1]) / 2.0)
            torso_dy = max(1.0, hip_y - sh_y)
            if thigh_dy < 0.45 * torso_dy:
                return "sitting", vis

        return "standing", vis
    except Exception:
        return "partial_body", vis


