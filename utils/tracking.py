"""
utils/tracking.py — Per-person state and history management.

PersonRecord stores everything we know about a tracked individual.
TrackingManager maintains the registry of all active persons.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import config
from config import HISTORY_LENGTH  # only used as the default deque size at creation time

_log = logging.getLogger("aivision")

# ---------------------------------------------------------------------------
# State machine states
# ---------------------------------------------------------------------------
STATE_NORMAL = "NORMAL"
STATE_NEAR_SHELF = "NEAR_SHELF"
STATE_INTERACTION = "INTERACTION"
STATE_SUSPICIOUS = "SUSPICIOUS"
STATE_ALERTED = "ALERTED"

# ---------------------------------------------------------------------------
# Product lifecycle states (per person — see utils/behavior.py).
# We don't have persistent per-object IDs from a generic COCO model, so this
# tracks "the object currently associated with this person's hand", not a
# specific physical item across the whole store. That's a real limitation,
# documented here rather than silently assumed away.
# ---------------------------------------------------------------------------
PRODUCT_NONE = "NONE"
PRODUCT_POSSIBLE_PICKUP = "POSSIBLE_PICKUP"
PRODUCT_HELD = "HELD"
PRODUCT_RETURNED = "RETURNED_TO_SHELF"
PRODUCT_MOVED_AWAY = "MOVED_AWAY_WITH_OBJECT"

# Valid state transitions.
#
# Design rule: the suspicion SCORE (computed every frame from real signals)
# is what decides how serious things are; this table's only job is to make
# sure the STATE can never jump straight to ALERTED except by dwelling in
# SUSPICIOUS for SUSPICIOUS_MIN_FRAMES with cooldown elapsed (enforced in
# utils/behavior.py, not here). Every other escalation path is intentionally
# open: a person who picks an item up (INTERACTION/NEAR_SHELF) and then
# WALKS AWAY WITH IT is no longer "near the shelf", but that is exactly the
# situation that should be allowed to reach SUSPICIOUS immediately — gating
# SUSPICIOUS behind NEAR_SHELF/INTERACTION-only transitions would silently
# cap the state at NEAR_SHELF even while the score keeps climbing.
VALID_TRANSITIONS: Dict[str, List[str]] = {
    STATE_NORMAL:      [STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS],
    STATE_NEAR_SHELF:  [STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS],
    STATE_INTERACTION: [STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS],
    STATE_SUSPICIOUS:  [STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED],
    STATE_ALERTED:     [STATE_NORMAL, STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED],
}


@dataclass
class FrameRecord:
    """Snapshot of a single frame's observations for one person."""
    timestamp: float
    bbox: Optional[list]                    # [x1, y1, x2, y2]
    center: Optional[Tuple[int, int]]
    left_wrist: Optional[Tuple[int, int]]
    right_wrist: Optional[Tuple[int, int]]
    near_shelf: bool
    hand_near_shelf: bool
    object_detected: bool
    state: str
    suspicion_score: float


@dataclass
class PersonRecord:
    """All accumulated knowledge about a tracked person."""
    track_id: int
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    # Dwell times (seconds) — anonymous, no identity
    total_dwell_seconds: float = 0.0          # time visible in camera
    shelf_dwell_seconds: float = 0.0          # time near / interacting with shelf
    interaction_dwell_seconds: float = 0.0    # time in INTERACTION-like activity
    _dwell_last_ts: float = field(default_factory=time.time)

    # Current frame info
    bbox: Optional[list] = None
    center: Optional[Tuple[int, int]] = None
    keypoints: Optional[object] = None     # raw numpy array from YOLO
    left_wrist: Optional[Tuple[int, int]] = None
    right_wrist: Optional[Tuple[int, int]] = None
    confidence: float = 0.0

    # Facial Expression Recognition & Full-Face Geometry
    expression: str = "NO_VISIBLE_FACE"
    expression_conf: float = 0.0
    expression_distribution: Dict[str, float] = field(default_factory=dict)
    face_bbox: Optional[list] = None         # [fx1, fy1, fx2, fy2] full face
    face_landmarks: Optional[list] = None    # [(x, y), ...] 5 key facial points
    face_status: str = "NO_VISIBLE_FACE"     # VALID | FACE_TOO_SMALL | LOW_QUALITY | NO_VISIBLE_FACE | UNCERTAIN
    visibility_status: str = "FULL_BODY"     # FULL_BODY | UPPER_BODY_ONLY | PARTIAL_BODY
    posture: str = "standing"                # standing | sitting | walking | partial_body | unknown
    match_status: str = "tracked"            # tracked | reidentified | uncertain | new
    reid_confidence: float = 1.0             # confidence of short-term track / re-ID association
    expression_history: Deque[Tuple[str, float]] = field(
        default_factory=lambda: deque(maxlen=5)
    )

    # State machine
    state: str = STATE_NORMAL
    state_frame_count: int = 0             # frames spent in current state

    # Scoring
    suspicion_score: float = 0.0
    score_components: Dict[str, float] = field(default_factory=dict)

    # Flags
    near_shelf: bool = False
    hand_near_shelf: bool = False
    sustained_interaction: bool = False
    object_interaction: bool = False
    moved_away_after_interaction: bool = False

    # How many separate times this person has approached the shelf zone
    # this session (counts on each not-near -> near transition, not every
    # frame). Repeated back-and-forth visits are a stronger signal than a
    # single long visit, and this is cheap to compute from data already
    # being tracked every frame.
    shelf_visit_count: int = 0
    _was_near_shelf_prev: bool = False

    # History (bounded deque). Size is taken from the live config at the
    # moment this person is first tracked — changing HISTORY_LENGTH later
    # applies to newly-tracked people immediately; existing deques keep
    # their original maxlen (Python deques can't be resized in place).
    history: Deque[FrameRecord] = field(
        default_factory=lambda: deque(maxlen=config.CFG.HISTORY_LENGTH)
    )

    # Alert tracking
    last_alert_time: float = 0.0
    total_alerts: int = 0

    # Interaction tracking — CONSECUTIVE-frame streaks, not lifetime totals.
    # `shelf_interaction_frames` / `hand_near_frames` reset after
    # config.CFG.INTERACTION_RESET_FRAMES consecutive frames with no signal,
    # so a person who disengages stops accumulating "sustained interaction".
    shelf_interaction_frames: int = 0
    hand_near_frames: int = 0
    away_from_shelf_streak: int = 0        # consecutive frames with no shelf/hand signal
    pre_interaction_center: Optional[Tuple[int, int]] = None  # position before shelf

    # Hand -> object spatial association (real wrist-to-bbox distance, see
    # utils.behavior.associate_hand_object). None when no object is
    # currently within HAND_OBJECT_PROXIMITY_PX of either wrist.
    held_object: Optional[Dict] = None                # primary {"class","conf","bbox","hand","distance"}
    held_objects: Dict[str, Optional[Dict]] = field(default_factory=lambda: {"left": None, "right": None})  # dual-hand items
    consecutive_object_frames: int = 0                 # streak with an association
    away_from_object_streak: int = 0                   # streak without one
    interaction_start_time: Optional[float] = None     # when the current object streak began

    # Product lifecycle (see PRODUCT_* constants above)
    product_state: str = PRODUCT_NONE
    product_state_changed_at: float = field(default_factory=time.time)

    # After a confirmed put-back, give the person a short "benefit of the
    # doubt" window where continuing to stand near / touch the same item
    # doesn't immediately re-accumulate the same suspicion it did before
    # the honest put-back was observed (see utils/behavior.py).
    putback_grace_frames: int = 0

    def update_state(self, new_state: str) -> None:
        """
        Transition to a new state if the transition is valid.
        Tracks how many consecutive frames we've been in the current state.
        """
        allowed = VALID_TRANSITIONS.get(self.state, [])
        if new_state not in allowed:
            # If transition not allowed, stay in current state
            self.state_frame_count += 1
            return

        if new_state == self.state:
            self.state_frame_count += 1
        else:
            self.state = new_state
            self.state_frame_count = 1

    def push_frame(self, record: FrameRecord) -> None:
        """Add a frame observation to the bounded history."""
        self.history.append(record)


    def update_dwell(self, now: Optional[float] = None) -> None:
        """Accumulate dwell clocks from last call (call once per processed frame)."""
        now = time.time() if now is None else now
        dt = max(0.0, min(2.0, now - float(getattr(self, "_dwell_last_ts", now) or now)))
        self._dwell_last_ts = now
        self.total_dwell_seconds = float(getattr(self, "total_dwell_seconds", 0.0) or 0.0) + dt
        if self.near_shelf or self.hand_near_shelf or self.state in (
            STATE_NEAR_SHELF, STATE_INTERACTION, STATE_SUSPICIOUS, STATE_ALERTED
        ):
            self.shelf_dwell_seconds = float(getattr(self, "shelf_dwell_seconds", 0.0) or 0.0) + dt
        if self.sustained_interaction or self.object_interaction or self.state == STATE_INTERACTION:
            self.interaction_dwell_seconds = float(getattr(self, "interaction_dwell_seconds", 0.0) or 0.0) + dt

    def motion_speed_px_s(self) -> float:
        """Approximate speed (px/s) from recent center positions + timestamps."""
        import math
        pts = [(fr.center, fr.timestamp) for fr in self.history if fr.center is not None]
        if len(pts) < 2:
            return 0.0
        (x0, y0), t0 = pts[0]
        (x1, y1), t1 = pts[-1]
        dist = math.hypot(float(x1) - float(x0), float(y1) - float(y0))
        dt = max(1e-3, float(t1) - float(t0))
        return round(dist / dt, 1)

    def movement_metrics(self, px_per_meter: float = 80.0) -> Dict[str, Any]:
        """
        Real movement metrics from coordinate history (no random values).
        Returns speed category, direction, approximate m/s, acceleration, stability.
        """
        import math
        pts = [(fr.center, fr.timestamp) for fr in self.history if fr.center is not None]
        out = {
            "speed_px_s": 0.0,
            "speed_m_s": 0.0,
            "speed_label": "STATIONARY",
            "direction": "NONE",
            "direction_arrow": "·",
            "displacement_px": 0.0,
            "acceleration": 0.0,
            "stability": 1.0,
            "sudden": False,
            "body_activity": "LOW",
        }
        if len(pts) < 2:
            return out
        # Use last N points for recent motion
        recent = pts[-min(15, len(pts)):]
        (x0, y0), t0 = recent[0]
        (x1, y1), t1 = recent[-1]
        dx = float(x1) - float(x0)
        dy = float(y1) - float(y0)
        dist = math.hypot(dx, dy)
        dt = max(1e-3, float(t1) - float(t0))
        speed_px = dist / dt
        speed_ms = speed_px / max(1.0, px_per_meter)
        out["speed_px_s"] = round(speed_px, 1)
        out["speed_m_s"] = round(speed_ms, 2)
        out["displacement_px"] = round(dist, 1)

        # Direction (image coords: +x right, +y down)
        if dist < 5:
            out["direction"] = "NONE"
            out["direction_arrow"] = "·"
        else:
            angle = math.degrees(math.atan2(-dy, dx))  # -dy so up is positive
            if -22.5 <= angle < 22.5:
                out["direction"] = "RIGHT"
                out["direction_arrow"] = "→"
            elif 22.5 <= angle < 67.5:
                out["direction"] = "UP-RIGHT"
                out["direction_arrow"] = "↗"
            elif 67.5 <= angle < 112.5:
                out["direction"] = "UP"
                out["direction_arrow"] = "↑"
            elif 112.5 <= angle < 157.5:
                out["direction"] = "UP-LEFT"
                out["direction_arrow"] = "↖"
            elif angle >= 157.5 or angle < -157.5:
                out["direction"] = "LEFT"
                out["direction_arrow"] = "←"
            elif -157.5 <= angle < -112.5:
                out["direction"] = "DOWN-LEFT"
                out["direction_arrow"] = "↙"
            elif -112.5 <= angle < -67.5:
                out["direction"] = "DOWN"
                out["direction_arrow"] = "↓"
            else:
                out["direction"] = "DOWN-RIGHT"
                out["direction_arrow"] = "↘"

        # Configurable thresholds (px/s) — read live
        cfg = config.CFG
        stationary_th = getattr(cfg, "MOVE_STATIONARY_PX_S", 15.0)
        slow_th = getattr(cfg, "MOVE_SLOW_PX_S", 60.0)
        normal_th = getattr(cfg, "MOVE_NORMAL_PX_S", 150.0)
        fast_th = getattr(cfg, "MOVE_FAST_PX_S", 280.0)
        sudden_th = getattr(cfg, "MOVE_SUDDEN_PX_S", 400.0)

        if speed_px < stationary_th:
            out["speed_label"] = "STATIONARY"
        elif speed_px < slow_th:
            out["speed_label"] = "SLOW"
        elif speed_px < normal_th:
            out["speed_label"] = "NORMAL"
        elif speed_px < fast_th:
            out["speed_label"] = "FAST"
        else:
            out["speed_label"] = "SUDDEN MOVEMENT"
            out["sudden"] = True
        if speed_px >= sudden_th:
            out["sudden"] = True
            out["speed_label"] = "SUDDEN MOVEMENT"

        # Simple acceleration from first/second half
        if len(recent) >= 4:
            mid = len(recent) // 2
            (xa, ya), ta = recent[0]
            (xb, yb), tb = recent[mid]
            (xc, yc), tc = recent[-1]
            s1 = math.hypot(xb - xa, yb - ya) / max(1e-3, tb - ta)
            s2 = math.hypot(xc - xb, yc - yb) / max(1e-3, tc - tb)
            out["acceleration"] = round(s2 - s1, 1)
            # Stability: inverse of path variance (straighter = higher)
            path_len = 0.0
            for i in range(1, len(recent)):
                path_len += math.hypot(
                    recent[i][0][0] - recent[i - 1][0][0],
                    recent[i][0][1] - recent[i - 1][0][1],
                )
            straight = math.hypot(xc - xa, yc - ya)
            out["stability"] = round(min(1.0, straight / max(1.0, path_len)), 2)

        # Body activity heuristic from wrist motion if present
        wrist_pts = []
        for fr in list(self.history)[-10:]:
            if fr.left_wrist:
                wrist_pts.append(fr.left_wrist)
            if fr.right_wrist:
                wrist_pts.append(fr.right_wrist)
        if len(wrist_pts) >= 4:
            wdist = 0.0
            for i in range(1, len(wrist_pts)):
                wdist += math.hypot(
                    wrist_pts[i][0] - wrist_pts[i - 1][0],
                    wrist_pts[i][1] - wrist_pts[i - 1][1],
                )
            if wdist > 120:
                out["body_activity"] = "HIGH"
            elif wdist > 40:
                out["body_activity"] = "MEDIUM"
            else:
                out["body_activity"] = "LOW"
        return out

    def clear_face_expression(self, status: str = "NO_VISIBLE_FACE") -> None:
        """
        Clear current emotion observation, confidence, distribution, and temporal
        smoothing history when the person's face is unavailable.
        Never presents a missing face as 'NEUTRAL'.
        """
        raw_st = (status or "NO_VISIBLE_FACE").strip().upper().replace(" ", "_")
        if "SMALL" in raw_st:
            norm_status = "FACE_TOO_SMALL"
        else:
            norm_status = "NO_VISIBLE_FACE"
        self.face_status = norm_status
        self.face_bbox = None
        self.face_landmarks = []
        self.expression = norm_status
        self.expression_conf = 0.0
        self.expression_distribution = {}
        self.expression_history.clear()

    def update_expression(
        self,
        new_expr: str,
        conf: float,
        quality_status: str = "VALID",
    ) -> str:
        """
        Updates expression using 5-frame temporal majority voting for VALID predictions.
        Enforces strict gating:
          - NO_VISIBLE_FACE / FACE_TOO_SMALL: clears history and sets confidence to 0.0.
          - LOW_QUALITY / UNCERTAIN: does NOT add to expression_history and does NOT
            silently convert to NEUTRAL or a confident emotion.
        """
        expr_clean = (new_expr or "UNCERTAIN").strip().upper().replace(" ", "_")
        q_clean = (quality_status or "VALID").strip().upper().replace(" ", "_")

        if q_clean in ("NO_VISIBLE_FACE", "NO_FACE", "FACE_TOO_SMALL") or expr_clean in (
            "NO_VISIBLE_FACE",
            "NO_FACE",
            "FACE_TOO_SMALL",
        ):
            target_st = "FACE_TOO_SMALL" if ("SMALL" in q_clean or "SMALL" in expr_clean) else "NO_VISIBLE_FACE"
            self.clear_face_expression(target_st)
            return self.expression

        if q_clean in ("LOW_QUALITY", "UNCERTAIN", "ERROR") or expr_clean in (
            "LOW_QUALITY",
            "UNCERTAIN",
            "ERROR",
        ):
            # Do NOT add low-quality or uncertain predictions to expression_history!
            self.face_status = "LOW_QUALITY" if ("LOW" in q_clean or "LOW" in expr_clean) else "UNCERTAIN"
            self.expression = "UNCERTAIN"
            self.expression_conf = 0.0
            return self.expression

        valid_emotions = {"ANGRY", "DISGUST", "FEAR", "HAPPY", "NEUTRAL", "SAD", "SURPRISE"}
        if expr_clean not in valid_emotions:
            self.face_status = "UNCERTAIN"
            self.expression = "UNCERTAIN"
            self.expression_conf = 0.0
            return self.expression

        self.face_status = "VALID"
        self.expression_history.append((expr_clean, float(conf or 0.0)))

        from collections import Counter
        # If happy or surprise is present in at least 2 of recent 5 frames with >= 35% conf, prioritize active emotion
        for active in ("HAPPY", "SURPRISE"):
            active_entries = [c for e, c in self.expression_history if e == active and c >= 35.0]
            if len(active_entries) >= 2:
                self.expression = active
                self.expression_conf = round(float(max(active_entries)), 1)
                return self.expression

        counts = Counter(e for e, _ in self.expression_history)
        most_common_expr, _ = counts.most_common(1)[0]
        matching_confs = [c for e, c in self.expression_history if e == most_common_expr]
        avg_conf = sum(matching_confs) / max(1, len(matching_confs))
        self.expression = most_common_expr
        self.expression_conf = round(avg_conf, 1)
        return self.expression

    def hand_movement_metrics(self) -> Dict[str, Any]:
        """
        Calculates instantaneous velocity, displacement, and direction vectors
        for both the left wrist (LW) and right wrist (RW) across recent frames.
        """
        import math
        out = {
            "left": {
                "direction": "STATIONARY",
                "direction_arrow": "•",
                "speed_px_s": 0.0,
                "displacement_px": 0.0,
                "vector": (0, 0),
                "status": "STATIONARY",
                "trail": [],
            },
            "right": {
                "direction": "STATIONARY",
                "direction_arrow": "•",
                "speed_px_s": 0.0,
                "displacement_px": 0.0,
                "vector": (0, 0),
                "status": "STATIONARY",
                "trail": [],
            }
        }

        for side, attr in (("left", "left_wrist"), ("right", "right_wrist")):
            pts: List[Tuple[Tuple[int, int], float]] = []
            for fr in self.history:
                pt = getattr(fr, attr, None)
                if pt is not None:
                    pts.append((pt, fr.timestamp))

            if not pts:
                continue

            out[side]["trail"] = [p[0] for p in pts[-8:]]

            if len(pts) < 2:
                continue

            recent = pts[-min(8, len(pts)):]
            (x0, y0), t0 = recent[0]
            (x1, y1), t1 = recent[-1]
            dx = float(x1 - x0)
            dy = float(y1 - y0)
            dist = math.hypot(dx, dy)
            dt = max(1e-3, float(t1 - t0))
            spd = dist / dt

            out[side]["displacement_px"] = round(dist, 1)
            out[side]["speed_px_s"] = round(spd, 1)
            out[side]["vector"] = (round(dx, 1), round(dy, 1))

            if dist < 12.0 or spd < 25.0:
                out[side]["direction"] = "STATIONARY"
                out[side]["direction_arrow"] = "•"
                out[side]["status"] = "STATIONARY"
            else:
                angle = math.degrees(math.atan2(-dy, dx))
                if -22.5 <= angle < 22.5:
                    dir_name, arrow = "MOVING_RIGHT", "→"
                elif 22.5 <= angle < 67.5:
                    dir_name, arrow = "MOVING_UP_RIGHT", "↗"
                elif 67.5 <= angle < 112.5:
                    dir_name, arrow = "MOVING_UP", "↑"
                elif 112.5 <= angle < 157.5:
                    dir_name, arrow = "MOVING_UP_LEFT", "↖"
                elif angle >= 157.5 or angle < -157.5:
                    dir_name, arrow = "MOVING_LEFT", "←"
                elif -157.5 <= angle < -112.5:
                    dir_name, arrow = "MOVING_DOWN_LEFT", "↙"
                elif -112.5 <= angle < -67.5:
                    dir_name, arrow = "MOVING_DOWN", "↓"
                else:
                    dir_name, arrow = "MOVING_DOWN_RIGHT", "↘"

                out[side]["direction"] = dir_name
                out[side]["direction_arrow"] = arrow

                if spd < 80.0:
                    out[side]["status"] = "SLOW"
                elif spd < 220.0:
                    out[side]["status"] = "NORMAL"
                elif spd < 380.0:
                    out[side]["status"] = "FAST"
                else:
                    out[side]["status"] = "SUDDEN"

        return out


    def recent_near_shelf_count(self, window: int = 10) -> int:
        """Count how many of the last `window` frames had near_shelf=True."""
        frames = list(self.history)[-window:]
        return sum(1 for f in frames if f.near_shelf)

    def recent_hand_near_count(self, window: int = 10) -> int:
        """Count how many of the last `window` frames had hand_near_shelf=True."""
        frames = list(self.history)[-window:]
        return sum(1 for f in frames if f.hand_near_shelf)


class TrackingManager:
    """
    Registry of all currently tracked persons.

    Responsible for:
    - Adding / updating person records
    - Removing stale records
    - Providing access by track_id
    """

    def __init__(self) -> None:
        self._persons: Dict[int, PersonRecord] = {}

    def get_or_create(self, track_id: int) -> PersonRecord:
        """Return existing record or create a new one."""
        if track_id not in self._persons:
            self._persons[track_id] = PersonRecord(track_id=track_id)
        return self._persons[track_id]

    def get(self, track_id: int) -> Optional[PersonRecord]:
        """Return an existing record, or None."""
        return self._persons.get(track_id)

    def all_persons(self) -> List[PersonRecord]:
        """Return a list of all tracked persons."""
        return list(self._persons.values())

    def remove_stale(self) -> List[int]:
        """
        Remove persons not seen for TRACKING_STALENESS_SECONDS.
        Returns list of removed track IDs.
        """
        now = time.time()
        staleness = config.CFG.TRACKING_STALENESS_SECONDS
        stale_ids = [
            tid
            for tid, p in self._persons.items()
            if now - p.last_seen > staleness
        ]
        for tid in stale_ids:
            del self._persons[tid]
        return stale_ids

    def count(self) -> int:
        return len(self._persons)

    def visible_ids(self) -> List[int]:
        return sorted(self._persons.keys())

    def clear(self) -> None:
        """Drop every tracked person and start fresh (used by Reset Session)."""
        self._persons.clear()


# ---------------------------------------------------------------------------
# Stable person-ID resolution
# ---------------------------------------------------------------------------
# Root cause of the old "Person #9000" bug: whenever the YOLO tracker (BoT-SORT
# / ByteTrack) temporarily failed to return a `box.id` for a detection (very
# common for a couple of frames on small/fast/occluded people), the previous
# code fell back to `9000 + i`, an index-based ID that is different on every
# single frame. That produced a brand-new fake "person" every frame, which
# cascaded into duplicate event-timeline entries, an inflated total_detected
# count, and a subject list that never stabilized.
#
# TrackIDResolver replaces that fallback with real short-term re-identification:
# a detection with no tracker ID this frame is matched, by IoU first and then
# centroid distance, against the last known position of every stable ID seen
# within the last `ttl_frames` processed frames. Only if nothing matches is a
# genuinely new, monotonically increasing, session-local ID allocated.
# ---------------------------------------------------------------------------

def _bbox_iou(a: Optional[list], b: Optional[list]) -> float:
    """Standard IoU between two [x1,y1,x2,y2] boxes. 0.0 on anything malformed."""
    if a is None or b is None:
        return 0.0
    try:
        ax1, ay1, ax2, ay2 = (float(v) for v in a[:4])
        bx1, by1, bx2, by2 = (float(v) for v in b[:4])
    except (TypeError, ValueError, IndexError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_centroid(bbox: Optional[list]) -> Optional[Tuple[float, float]]:
    if bbox is None:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    except (TypeError, ValueError, IndexError):
        return None


def _compute_torso_histogram(frame_bgr: Any, bbox: Optional[list]) -> Optional[Any]:
    """
    Compute a fast 24-bin normalized HSV torso histogram (16 Hue + 8 Saturation)
    from the central torso region of a person bbox (~0.06ms on CPU).
    Used as a lightweight short-term appearance cue during occlusion recovery.
    """
    if frame_bgr is None or bbox is None:
        return None
    try:
        import cv2
        import numpy as np

        if not hasattr(frame_bgr, "shape") or frame_bgr.size == 0:
            return None
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        bw, bh = x2 - x1, y2 - y1
        if bw < 20 or bh < 30:
            return None
        tx1 = int(max(0, min(w_img - 1, x1 + 0.20 * bw)))
        tx2 = int(max(tx1 + 4, min(w_img, x2 - 0.20 * bw)))
        ty1 = int(max(0, min(h_img - 1, y1 + 0.18 * bh)))
        ty2 = int(max(ty1 + 4, min(h_img, y1 + 0.68 * bh)))
        patch = frame_bgr[ty1:ty2, tx1:tx2]
        if patch is None or patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6:
            return None
        return vec / norm
    except Exception:
        return None


def _hist_cosine_similarity(h1: Optional[Any], h2: Optional[Any]) -> Optional[float]:
    if h1 is None or h2 is None:
        return None
    try:
        import numpy as np

        return float(np.clip(np.dot(h1, h2), 0.0, 1.0))
    except Exception:
        return None


class TrackIDResolver:
    """
    Produces a stable, session-local, monotonically increasing person ID for
    every pose detection in a frame, robust to brief YOLO tracker ID gaps.

    Enhancements (Phase 5):
      - Velocity-predicted centroid & bounding-box projection during short occlusions.
      - Lightweight HSV torso appearance histogram similarity to prevent ID swaps
        between differently dressed people.
      - Global best-first 1-to-1 batch assignment (`resolve_batch`) so order of
        detections never causes sub-optimal ID hijacking.
      - Explicit separation of short-term `track_id` and re-ID `match_status`
        (`'tracked'`, `'reidentified'`, `'uncertain'`, `'new'`).
    """

    def __init__(
        self,
        ttl_frames: int = 20,
        iou_threshold: float = 0.30,
        centroid_max_px: float = 120.0,
        appearance_min_sim: float = 0.35,
    ) -> None:
        self.ttl_frames = ttl_frames
        self.iou_threshold = iou_threshold
        self.centroid_max_px = centroid_max_px
        self.appearance_min_sim = appearance_min_sim
        self._next_id = 1
        self._tracker_to_stable: Dict[int, int] = {}
        self._recent: Dict[int, Dict[str, Any]] = {}
        self._frame_idx = 0

    def reset(self) -> None:
        """Full reset — used by Reset Session so IDs restart at 1."""
        self._next_id = 1
        self._tracker_to_stable.clear()
        self._recent.clear()
        self._frame_idx = 0
        _log.info("[tracking] TrackIDResolver reset — IDs restart at 1")

    def begin_frame(self) -> None:
        """Call once per processed frame, before resolving that frame's detections."""
        self._frame_idx += 1
        stale = [
            sid
            for sid, info in self._recent.items()
            if self._frame_idx - info["last_frame"] > self.ttl_frames
        ]
        if stale:
            stale_set = set(stale)
            for sid in stale:
                del self._recent[sid]
            dead_raw_ids = [
                raw_id
                for raw_id, mapped_sid in self._tracker_to_stable.items()
                if mapped_sid in stale_set
            ]
            for raw_id in dead_raw_ids:
                del self._tracker_to_stable[raw_id]

    def _score_candidate(
        self,
        bbox: Optional[list],
        cand_hist: Optional[Any],
        info: Dict[str, Any],
    ) -> Tuple[bool, float]:
        """
        Evaluate whether `bbox` can match a recent track `info`.
        Returns (is_valid_match, composite_score in [0, 1]).
        """
        if bbox is None or info.get("bbox") is None:
            return False, 0.0

        prev_bbox = info["bbox"]
        dt_frames = max(1, min(8, self._frame_idx - int(info.get("last_frame", self._frame_idx))))
        vx, vy = info.get("velocity", (0.0, 0.0))

        # Predict bbox shifted by constant-velocity motion model
        pred_bbox = [
            float(prev_bbox[0]) + vx * dt_frames,
            float(prev_bbox[1]) + vy * dt_frames,
            float(prev_bbox[2]) + vx * dt_frames,
            float(prev_bbox[3]) + vy * dt_frames,
        ]

        iou_raw = _bbox_iou(bbox, prev_bbox)
        iou_pred = _bbox_iou(bbox, pred_bbox)
        best_iou = max(iou_raw, iou_pred)

        c_now = _bbox_centroid(bbox)
        c_prev = _bbox_centroid(prev_bbox)
        c_pred = _bbox_centroid(pred_bbox)
        if c_now is None or c_prev is None:
            return False, 0.0

        dist_raw = ((c_now[0] - c_prev[0]) ** 2 + (c_now[1] - c_prev[1]) ** 2) ** 0.5
        dist_pred = (
            ((c_now[0] - c_pred[0]) ** 2 + (c_now[1] - c_pred[1]) ** 2) ** 0.5
            if c_pred is not None
            else dist_raw
        )
        best_dist = min(dist_raw, dist_pred)

        app_sim = _hist_cosine_similarity(cand_hist, info.get("hist"))
        if app_sim is not None and app_sim < self.appearance_min_sim and best_iou < 0.45:
            # Appearance clearly mismatches (different torso clothing histogram)
            return False, 0.0

        if best_iou >= self.iou_threshold:
            spatial_score = 0.55 * best_iou + 0.45 * max(0.0, 1.0 - best_dist / max(1.0, self.centroid_max_px * 1.5))
            if app_sim is not None:
                spatial_score = 0.75 * spatial_score + 0.25 * app_sim
            return True, float(min(1.0, spatial_score + 0.25))

        if best_dist < self.centroid_max_px:
            dist_score = max(0.0, 1.0 - best_dist / max(1.0, self.centroid_max_px))
            score = 0.65 * dist_score + 0.35 * best_iou
            if app_sim is not None:
                score = 0.70 * score + 0.30 * app_sim
            return True, float(min(0.95, score))

        return False, 0.0

    def _update_recent_entry(
        self,
        stable_id: int,
        bbox: Optional[list],
        cand_hist: Optional[Any] = None,
    ) -> None:
        prev = self._recent.get(stable_id)
        vx, vy = (0.0, 0.0)
        if prev is not None and prev.get("bbox") is not None and bbox is not None:
            c_now = _bbox_centroid(bbox)
            c_prev = _bbox_centroid(prev["bbox"])
            dt = max(1, self._frame_idx - int(prev.get("last_frame", self._frame_idx - 1)))
            if c_now is not None and c_prev is not None and dt <= 8:
                inst_vx = (c_now[0] - c_prev[0]) / dt
                inst_vy = (c_now[1] - c_prev[1]) / dt
                old_vx, old_vy = prev.get("velocity", (0.0, 0.0))
                vx = 0.6 * inst_vx + 0.4 * old_vx
                vy = 0.6 * inst_vy + 0.4 * old_vy

        merged_hist = cand_hist
        if cand_hist is not None and prev is not None and prev.get("hist") is not None:
            try:
                import numpy as np

                blend = 0.7 * cand_hist + 0.3 * prev["hist"]
                norm = float(np.linalg.norm(blend))
                if norm > 1e-6:
                    merged_hist = blend / norm
            except Exception:
                merged_hist = cand_hist
        elif cand_hist is None and prev is not None:
            merged_hist = prev.get("hist")

        self._recent[stable_id] = {
            "bbox": bbox,
            "last_frame": self._frame_idx,
            "velocity": (vx, vy),
            "hist": merged_hist,
        }

    def _match_recent_with_score(
        self,
        bbox: Optional[list],
        claimed: set,
        cand_hist: Optional[Any] = None,
    ) -> Tuple[Optional[int], float]:
        if bbox is None:
            return None, 0.0

        # Prioritize direct IoU overlap first, then centroid/velocity/appearance score
        best_iou_id, best_iou, best_iou_score = None, 0.0, 0.0
        for sid, info in self._recent.items():
            if sid in claimed:
                continue
            ok, sc = self._score_candidate(bbox, cand_hist, info)
            if not ok:
                continue
            iou = _bbox_iou(bbox, info["bbox"])
            if iou >= self.iou_threshold and iou > best_iou:
                best_iou = iou
                best_iou_id = sid
                best_iou_score = sc
        if best_iou_id is not None:
            return best_iou_id, best_iou_score

        best_id, best_score = None, 0.0
        for sid, info in self._recent.items():
            if sid in claimed:
                continue
            ok, sc = self._score_candidate(bbox, cand_hist, info)
            if ok and sc > best_score:
                best_score = sc
                best_id = sid
        return best_id, best_score

    def _match_recent(
        self,
        bbox: Optional[list],
        claimed: set,
        frame_bgr: Optional[Any] = None,
    ) -> Optional[int]:
        """Find the best still-fresh stable ID whose last bbox/velocity/appearance matches."""
        cand_hist = _compute_torso_histogram(frame_bgr, bbox) if frame_bgr is not None else None
        sid, _ = self._match_recent_with_score(bbox, claimed, cand_hist=cand_hist)
        return sid

    def resolve_with_info(
        self,
        tracker_id: Optional[int],
        bbox: Optional[list],
        claimed: set,
        frame_bgr: Optional[Any] = None,
    ) -> Tuple[int, str, float]:
        """
        Resolve detection to `(stable_id, match_status, reid_confidence)`.
        `match_status` is one of: `'tracked'`, `'reidentified'`, `'uncertain'`, `'new'`.
        """
        stable_id: Optional[int] = None
        match_status = "tracked"
        reid_conf = 1.0
        cand_hist = _compute_torso_histogram(frame_bgr, bbox) if frame_bgr is not None else None

        if tracker_id is not None:
            stable_id = self._tracker_to_stable.get(tracker_id)
            if stable_id is not None and (stable_id in claimed or stable_id not in self._recent):
                stable_id = None
            if stable_id is None:
                stable_id, score = self._match_recent_with_score(bbox, claimed, cand_hist=cand_hist)
                if stable_id is not None:
                    match_status = "reidentified" if score >= 0.55 else "uncertain"
                    reid_conf = round(float(score), 2)
                else:
                    stable_id = self._next_id
                    self._next_id += 1
                    match_status = "new"
                    reid_conf = 1.0
                self._tracker_to_stable[tracker_id] = stable_id
            else:
                match_status = "tracked"
                reid_conf = 1.0
        else:
            stable_id, score = self._match_recent_with_score(bbox, claimed, cand_hist=cand_hist)
            if stable_id is not None:
                match_status = "reidentified" if score >= 0.55 else "uncertain"
                reid_conf = round(float(score), 2)
            else:
                stable_id = self._next_id
                self._next_id += 1
                match_status = "new"
                reid_conf = 1.0

        claimed.add(stable_id)
        self._update_recent_entry(stable_id, bbox, cand_hist=cand_hist)
        return stable_id, match_status, reid_conf

    def resolve(
        self,
        tracker_id: Optional[int],
        bbox: Optional[list],
        claimed: set,
        frame_bgr: Optional[Any] = None,
    ) -> int:
        """
        Return the stable person ID for one detection this frame (backward-compatible).
        """
        stable_id, _, _ = self.resolve_with_info(tracker_id, bbox, claimed, frame_bgr=frame_bgr)
        return stable_id

    def resolve_batch(
        self,
        detections: List[Dict[str, Any]],
        frame_bgr: Optional[Any] = None,
    ) -> List[Tuple[int, str, float]]:
        """
        Global 1-to-1 greedy assignment across all detections in a single frame.
        Prevents detection-order bias when multiple tracks recover simultaneously.

        Each item in `detections` should have `"raw_tracker_id"` (or `"tracker_id"`) and `"bbox"`.
        Returns list of `(stable_id, match_status, reid_confidence)` aligned with `detections`.
        """
        n = len(detections)
        if n == 0:
            return []

        results: List[Optional[Tuple[int, str, float]]] = [None] * n
        claimed: set = set()
        hists = [
            _compute_torso_histogram(frame_bgr, d.get("bbox")) if frame_bgr is not None else None
            for d in detections
        ]

        # Pass 1: Assign detections whose raw tracker_id already maps to an active, unclaimed stable_id
        unassigned_indices = []
        for idx, det in enumerate(detections):
            raw_tid = det.get("raw_tracker_id", det.get("tracker_id"))
            bbox = det.get("bbox")
            if raw_tid is not None and raw_tid in self._tracker_to_stable:
                sid = self._tracker_to_stable[raw_tid]
                if sid not in claimed and sid in self._recent:
                    claimed.add(sid)
                    self._update_recent_entry(sid, bbox, cand_hist=hists[idx])
                    results[idx] = (sid, "tracked", 1.0)
                    continue
            unassigned_indices.append(idx)

        # Pass 2: Global best-first matching between unassigned detections and unclaimed recent tracks
        if unassigned_indices and self._recent:
            pair_candidates: List[Tuple[float, int, int]] = []
            for idx in unassigned_indices:
                bbox = detections[idx].get("bbox")
                for sid, info in self._recent.items():
                    if sid in claimed:
                        continue
                    ok, score = self._score_candidate(bbox, hists[idx], info)
                    if ok:
                        pair_candidates.append((score, idx, sid))

            pair_candidates.sort(key=lambda item: item[0], reverse=True)
            matched_det_indices = set()
            for score, idx, sid in pair_candidates:
                if idx in matched_det_indices or sid in claimed:
                    continue
                matched_det_indices.add(idx)
                claimed.add(sid)
                raw_tid = detections[idx].get("raw_tracker_id", detections[idx].get("tracker_id"))
                if raw_tid is not None:
                    self._tracker_to_stable[raw_tid] = sid
                self._update_recent_entry(sid, detections[idx].get("bbox"), cand_hist=hists[idx])
                m_status = "reidentified" if score >= 0.55 else "uncertain"
                results[idx] = (sid, m_status, round(float(score), 2))

            unassigned_indices = [i for i in unassigned_indices if i not in matched_det_indices]

        # Pass 3: Mint new stable IDs for genuinely new detections
        for idx in unassigned_indices:
            sid = self._next_id
            self._next_id += 1
            raw_tid = detections[idx].get("raw_tracker_id", detections[idx].get("tracker_id"))
            if raw_tid is not None:
                self._tracker_to_stable[raw_tid] = sid
            claimed.add(sid)
            self._update_recent_entry(sid, detections[idx].get("bbox"), cand_hist=hists[idx])
            results[idx] = (sid, "new", 1.0)

        return [r for r in results if r is not None]
