"""
utils/behavior.py — Spatial analysis, temporal behavior analysis,
                    and explainable suspicion scoring.

This module NEVER makes criminal accusations of any kind.
It computes a HEURISTIC SUSPICION SCORE based on observable behavior.
All decisions require HUMAN VERIFICATION.

All thresholds are read from `config.CFG` at CALL TIME (not imported once
at module load), so changes made through the Configuration page take effect
on the very next frame. See config.py's module docstring for why this
matters.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import config
from utils.extensions import fp_learner
from utils.tracking import (
    FrameRecord,
    PersonRecord,
    PRODUCT_HELD,
    PRODUCT_MOVED_AWAY,
    PRODUCT_NONE,
    PRODUCT_POSSIBLE_PICKUP,
    PRODUCT_RETURNED,
    STATE_ALERTED,
    STATE_INTERACTION,
    STATE_NEAR_SHELF,
    STATE_NORMAL,
    STATE_SUSPICIOUS,
)

# ---------------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------------

def _shelf_roi(
    frame_w: Optional[int] = None,
    frame_h: Optional[int] = None,
    camera_id: Optional[object] = None,
) -> Tuple[int, int, int, int]:
    """Current shelf ROI, read live from config with optional resolution scaling & bounds clamping."""
    cfg = config.CFG
    if hasattr(cfg, "get_scaled_shelf_roi"):
        return cfg.get_scaled_shelf_roi(frame_w=frame_w, frame_h=frame_h, camera_id=camera_id)
    return cfg.SHELF_X1, cfg.SHELF_Y1, cfg.SHELF_X2, cfg.SHELF_Y2


class CameraSceneShiftDetector:
    """
    Lightweight camera movement / scene-shift detector for fixed-ROI validation.
    Samples a coarse 32x24 grayscale edge grid of the background scene and compares
    it against the reference baseline captured at camera start / ROI calibration.
    If the camera is physically bumped or panned, flags `scene_shifted=True` so the
    dashboard can warn that the Shelf ROI may need recalibration.
    """

    def __init__(self, shift_threshold: float = 0.42, confirm_frames: int = 4) -> None:
        self.shift_threshold = shift_threshold
        self.confirm_frames = confirm_frames
        self._ref_signature: Optional[object] = None
        self._streak: int = 0
        self.scene_shifted: bool = False
        self.shift_score: float = 0.0

    def reset(self) -> None:
        self._ref_signature = None
        self._streak = 0
        self.scene_shifted = False
        self.shift_score = 0.0

    def _compute_signature(self, frame_bgr: object) -> Optional[object]:
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            return None
        try:
            import cv2
            import numpy as np

            if frame_bgr.size == 0:
                return None
            small = cv2.resize(frame_bgr, (32, 24), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if len(small.shape) == 3 else small
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy).flatten()
            norm = float(np.linalg.norm(mag))
            if norm <= 1e-5:
                return gray.astype(np.float32).flatten() / max(1.0, float(np.linalg.norm(gray)))
            return mag / norm
        except Exception:
            return None

    def check_frame(self, frame_bgr: object) -> Dict[str, object]:
        sig = self._compute_signature(frame_bgr)
        if sig is None:
            return {"scene_shifted": self.scene_shifted, "shift_score": self.shift_score}
        if self._ref_signature is None:
            self._ref_signature = sig
            self._streak = 0
            self.scene_shifted = False
            self.shift_score = 0.0
            return {"scene_shifted": False, "shift_score": 0.0}

        import numpy as np

        sim = float(np.clip(np.dot(self._ref_signature, sig), -1.0, 1.0))
        diff = round(max(0.0, 1.0 - sim), 3)
        self.shift_score = diff
        if diff >= self.shift_threshold:
            self._streak += 1
            if self._streak >= self.confirm_frames:
                self.scene_shifted = True
        else:
            self._streak = max(0, self._streak - 1)
            if self._streak == 0:
                self.scene_shifted = False
        return {"scene_shifted": self.scene_shifted, "shift_score": self.shift_score}


SCENE_SHIFT_DETECTOR = CameraSceneShiftDetector()


def point_inside_roi(
    point: Optional[Tuple[int, int]],
    x1: Optional[int] = None,
    y1: Optional[int] = None,
    x2: Optional[int] = None,
    y2: Optional[int] = None,
) -> bool:
    """Return True if `point` is inside the ROI rectangle (default: shelf ROI)."""
    if point is None:
        return False
    if x1 is None:
        x1, y1, x2, y2 = _shelf_roi()
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def distance_to_roi(
    point: Optional[Tuple[int, int]],
    x1: Optional[int] = None,
    y1: Optional[int] = None,
    x2: Optional[int] = None,
    y2: Optional[int] = None,
) -> float:
    """
    Minimum Euclidean distance from `point` to the boundary (or interior)
    of the rectangle (default: shelf ROI). Returns 0.0 if inside.
    """
    if point is None:
        return float("inf")
    if x1 is None:
        x1, y1, x2, y2 = _shelf_roi()
    px, py = float(point[0]), float(point[1])
    cx = max(float(x1), min(px, float(x2)))
    cy = max(float(y1), min(py, float(y2)))
    return math.hypot(px - cx, py - cy)


def bbox_inside_roi(bbox: Optional[list], x1: int, y1: int, x2: int, y2: int) -> bool:
    """True if the bbox center falls inside the given ROI."""
    if bbox is None:
        return False
    try:
        cx = (float(bbox[0]) + float(bbox[2])) / 2.0
        cy = (float(bbox[1]) + float(bbox[3])) / 2.0
    except (TypeError, ValueError, IndexError):
        return False
    return x1 <= cx <= x2 and y1 <= cy <= y2


def person_near_shelf(center: Optional[Tuple[int, int]]) -> bool:
    """True if the person's center is inside or close to the shelf ROI (or any active zone)."""
    if center is None:
        return False
    prox = config.CFG.HAND_SHELF_PROXIMITY_PX
    if getattr(config.CFG, "MULTI_ZONE_ENABLED", False):
        zones = getattr(config.CFG, "ZONES", []) or []
        for z in zones:
            roi = z.get("roi")
            if roi and len(roi) == 4:
                if point_inside_roi(center, *roi) or distance_to_roi(center, *roi) < prox * 2:
                    return True
    return point_inside_roi(center) or distance_to_roi(center) < prox * 2


def hand_near_shelf(
    left_wrist: Optional[Tuple[int, int]],
    right_wrist: Optional[Tuple[int, int]],
) -> bool:
    """True if either wrist is inside or close to the shelf ROI (or any active zone)."""
    prox = config.CFG.HAND_SHELF_PROXIMITY_PX
    zones_to_check = []
    if getattr(config.CFG, "MULTI_ZONE_ENABLED", False):
        for z in getattr(config.CFG, "ZONES", []) or []:
            roi = z.get("roi")
            if roi and len(roi) == 4:
                zones_to_check.append(roi)
    if not zones_to_check:
        zones_to_check.append(_shelf_roi())

    for wrist in (left_wrist, right_wrist):
        if wrist is None:
            continue
        for zroi in zones_to_check:
            if point_inside_roi(wrist, *zroi) or distance_to_roi(wrist, *zroi) < prox:
                return True
    return False


def euclidean(a: Optional[Tuple[int, int]], b: Optional[Tuple[int, int]]) -> float:
    """Euclidean distance between two points, or inf if either is None."""
    if a is None or b is None:
        return float("inf")
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _bbox_nearest_point(bbox: list, point: Tuple[int, int]) -> float:
    """Distance from `point` to the nearest edge/interior of `bbox`."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    px, py = float(point[0]), float(point[1])
    cx = max(x1, min(px, x2))
    cy = max(y1, min(py, y2))
    return math.hypot(px - cx, py - cy)


# ---------------------------------------------------------------------------
# Hand -> Object spatial association (section 6 of the design brief)
# ---------------------------------------------------------------------------

def associate_hand_object(
    left_wrist: Optional[Tuple[int, int]],
    right_wrist: Optional[Tuple[int, int]],
    objects: Optional[List[dict]],
    person_bbox: Optional[list] = None,
) -> Optional[Dict]:
    """
    Find the closest detected object to either wrist within proximity,
    or overlapping the person's upper body when wrists are off-screen.
    """
    if not objects:
        return None
    prox = getattr(config.CFG, "HAND_OBJECT_PROXIMITY_PX", 90)
    best: Optional[Dict] = None
    for hand_name, wrist in (("left", left_wrist), ("right", right_wrist)):
        if wrist is None:
            continue
        for obj in objects:
            bbox = obj.get("bbox")
            if bbox is None:
                continue
            try:
                dist = _bbox_nearest_point(bbox, wrist)
            except (TypeError, ValueError, IndexError):
                continue
            if dist > prox:
                continue
            if best is None or dist < best["distance"]:
                best = {
                    "class": obj.get("class", "object"),
                    "conf": float(obj.get("conf", 0.0)),
                    "bbox": bbox,
                    "hand": hand_name,
                    "distance": round(dist, 1),
                }

    # Fallback when wrists are not in frame (e.g. sitting close at desk):
    if best is None and person_bbox is not None:
        px1, py1, px2, py2 = [float(v) for v in person_bbox]
        for obj in objects:
            bbox = obj.get("bbox")
            if not bbox:
                continue
            ox1, oy1, ox2, oy2 = [float(v) for v in bbox]
            # Check overlap with person's body
            inter_x1 = max(px1, ox1)
            inter_y1 = max(py1, oy1)
            inter_x2 = min(px2, ox2)
            inter_y2 = min(py2, oy2)
            if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                obj_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
                inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                if inter_area / obj_area >= 0.35:
                    return {
                        "class": obj.get("class", "object"),
                        "conf": float(obj.get("conf", 0.0)),
                        "bbox": bbox,
                        "hand": "held",
                        "distance": 0.0,
                    }
    return best


def associate_both_hands(
    left_wrist: Optional[Tuple[int, int]],
    right_wrist: Optional[Tuple[int, int]],
    objects: Optional[List[dict]],
    person_bbox: Optional[list] = None,
) -> Dict[str, Optional[Dict]]:
    """
    Independently associates objects with the left and right wrists,
    enabling simultaneous tracking of multiple items (e.g. phone in one hand,
    store product in the other hand).
    """
    out: Dict[str, Optional[Dict]] = {"left": None, "right": None}
    if not objects:
        return out

    prox = getattr(config.CFG, "HAND_OBJECT_PROXIMITY_PX", 90)

    for hand_name, wrist in (("left", left_wrist), ("right", right_wrist)):
        if wrist is None:
            continue
        best = None
        for obj in objects:
            bbox = obj.get("bbox")
            if bbox is None:
                continue
            try:
                dist = _bbox_nearest_point(bbox, wrist)
            except (TypeError, ValueError, IndexError):
                continue
            if dist > prox:
                continue
            if best is None or dist < best["distance"]:
                best = {
                    "class": obj.get("class", "object"),
                    "conf": float(obj.get("conf", 0.0)),
                    "bbox": bbox,
                    "hand": hand_name,
                    "distance": round(dist, 1),
                }
        out[hand_name] = best

    # Fallback to desk/body overlap if neither wrist detected an item
    if out["left"] is None and out["right"] is None and person_bbox is not None:
        single = associate_hand_object(left_wrist, right_wrist, objects, person_bbox)
        if single:
            out["left"] = single

    return out


def _update_product_state(person: PersonRecord, is_near_shelf: bool) -> None:
    """
    Advance the per-person product lifecycle state machine using the
    hand-object association already stored on `person.held_object` this
    frame (see update_person_behavior). See PRODUCT_* constants for states.

    NORMAL BEHAVIOR REDUCES SUSPICION: PRODUCT_RETURNED is meaningful
    negative evidence and is applied as a strong score de-escalation by
    the caller.
    """
    now = time.time()
    held = person.held_object
    x1, y1, x2, y2 = _shelf_roi()
    prev_state = person.product_state

    if held is not None:
        person.away_from_object_streak = 0
        person.consecutive_object_frames += 1
        if person.interaction_start_time is None:
            person.interaction_start_time = now

        obj_on_shelf = bbox_inside_roi(held["bbox"], x1, y1, x2, y2)

        if prev_state == PRODUCT_NONE:
            new_state = PRODUCT_POSSIBLE_PICKUP if obj_on_shelf else PRODUCT_HELD
        elif prev_state == PRODUCT_POSSIBLE_PICKUP:
            if obj_on_shelf:
                new_state = PRODUCT_POSSIBLE_PICKUP
            else:
                new_state = PRODUCT_HELD  # object left the shelf region while still in-hand
        elif prev_state in (PRODUCT_HELD, PRODUCT_MOVED_AWAY):
            if obj_on_shelf:
                new_state = PRODUCT_RETURNED  # put back — negative evidence
                person.putback_grace_frames = max(
                    person.putback_grace_frames, 2 * config.CFG.INTERACTION_RESET_FRAMES
                )
            elif not is_near_shelf:
                new_state = PRODUCT_MOVED_AWAY
            else:
                new_state = PRODUCT_HELD
        elif prev_state == PRODUCT_RETURNED:
            # Picked it back up again after returning it
            new_state = PRODUCT_POSSIBLE_PICKUP if obj_on_shelf else PRODUCT_HELD
        else:
            new_state = PRODUCT_HELD

        person.held_object_class = held["class"]
    else:
        person.consecutive_object_frames = 0
        person.away_from_object_streak += 1
        reset_frames = config.CFG.INTERACTION_RESET_FRAMES
        if person.away_from_object_streak >= reset_frames:
            # Hand has been empty long enough that we consider this
            # interaction cycle fully over.
            new_state = PRODUCT_NONE
            person.interaction_start_time = None
            person.held_object_class = None
        else:
            new_state = prev_state  # brief gap — likely pose/tracking noise, hold state

    if new_state != prev_state:
        person.product_state = new_state
        person.product_state_changed_at = now


# ---------------------------------------------------------------------------
# Suspicion scoring
# ---------------------------------------------------------------------------

def compute_suspicion_score(person: PersonRecord) -> Tuple[float, dict]:
    """
    Compute a HEURISTIC SUSPICION SCORE (0.0 - 1.0) for the given person.

    This is NOT a probability. It is an explainable heuristic derived from
    observable spatial and temporal behaviors. Human verification is
    required for any action taken as a result.

    Returns:
        (raw_score_this_frame, components_dict)

    NOTE: this returns the RAW instantaneous score. `update_person_behavior`
    applies decay/hysteresis on top of this so the score doesn't flicker or
    (the old bug) get permanently stuck high once a signal has ever fired.
    """
    cfg = config.CFG
    components: dict = {}
    score = 0.0

    if person.near_shelf:
        components["shelf_proximity"] = cfg.SCORE_NEAR_SHELF
        score += cfg.SCORE_NEAR_SHELF

    if person.hand_near_shelf:
        components["hand_proximity"] = cfg.SCORE_HAND_NEAR_SHELF
        score += cfg.SCORE_HAND_NEAR_SHELF

    # Give a person who just demonstrably put an item back a brief benefit
    # of the doubt: continuing to stand there / touch the same item doesn't
    # re-accumulate at full strength right away. This is what makes a
    # put-back a real, felt de-escalation instead of one that gets erased
    # within a couple of frames by the person simply still standing there.
    in_grace = person.putback_grace_frames > 0
    grace_factor = 0.4 if in_grace else 1.0

    if person.sustained_interaction:
        components["sustained_interaction"] = cfg.SCORE_SUSTAINED_INTERACTION * grace_factor
        score += cfg.SCORE_SUSTAINED_INTERACTION * grace_factor

    if person.object_interaction:
        components["object_interaction"] = cfg.SCORE_OBJECT_INTERACTION * grace_factor
        score += cfg.SCORE_OBJECT_INTERACTION * grace_factor

    if person.product_state == PRODUCT_MOVED_AWAY:
        # Strong, dedicated signal: we watched a specific object leave the
        # shelf region while associated with this person's hand, and the
        # person then moved away with it. This is the single most
        # predictive piece of evidence available, so it dominates the
        # score on its own rather than relying on several weak signals
        # that individually fade once the person leaves the shelf area.
        components["confirmed_removal"] = cfg.SCORE_CONFIRMED_REMOVAL
        score += cfg.SCORE_CONFIRMED_REMOVAL
    elif person.moved_away_after_interaction:
        # Legacy generic "walked away after interacting" signal (no
        # confirmed held object) — kept as a weaker fallback.
        components["movement_away"] = cfg.SCORE_MOVEMENT_AWAY * 0.5
        score += cfg.SCORE_MOVEMENT_AWAY * 0.5

    if not in_grace:
        history = list(person.history)
        eff_thr = fp_learner.effective_threshold(cfg.SUSPICION_THRESHOLD)
        suspicious_frames = sum(1 for f in history if f.suspicion_score >= eff_thr)
        if suspicious_frames >= cfg.SUSPICIOUS_MIN_FRAMES:
            components["repeated_pattern"] = cfg.SCORE_REPEATED_PATTERN
            score += cfg.SCORE_REPEATED_PATTERN

    # NOTE: Facial emotion (FEAR, ANGRY, HAPPY, etc.) is intentionally NOT used
    # to increase or decrease the suspicion/threat score. Emotion is displayed
    # strictly as informational behavioral telemetry on Screen 01 and is never
    # treated as evidence of harmful or suspicious intent.

    # --- Negative evidence: returning an item to the shelf is meaningful ---
    # This does not just fail to add points — it actively signals normal
    # behavior, applied as a strong de-escalation in update_person_behavior.
    if person.product_state == PRODUCT_RETURNED:
        components["returned_to_shelf"] = -1.0  # marker; magnitude applied by caller

    score = max(0.0, min(1.0, score))
    return score, components


# ---------------------------------------------------------------------------
# State machine update
# ---------------------------------------------------------------------------

def update_person_behavior(
    person: PersonRecord,
    center: Optional[Tuple[int, int]],
    left_wrist: Optional[Tuple[int, int]],
    right_wrist: Optional[Tuple[int, int]],
    detected_objects: Optional[List[dict]] = None,
) -> None:
    """
    Update `person` in-place with new spatial/temporal observations.
    Called once per frame per tracked person.

    `detected_objects` is the list of YOLO detections for this frame
    (each a dict with "class"/"conf"/"bbox"). Passing the raw object list
    (rather than a pre-computed boolean) is what lets this function do a
    real wrist-to-object distance association instead of a crude
    "something overlaps the person's whole bounding box" proxy.
    """
    cfg = config.CFG
    now = time.time()
    person.last_seen = now
    person.center = center
    person.left_wrist = left_wrist
    person.right_wrist = right_wrist

    # --- Spatial flags ---
    is_near_shelf = person_near_shelf(center)
    is_hand_near = hand_near_shelf(left_wrist, right_wrist)
    person.near_shelf = is_near_shelf
    person.hand_near_shelf = is_hand_near

    # --- Shelf visit counter: count each NOT-near -> near transition, not
    # every frame while near (so one long visit = 1, not thousands). ---
    was_near = bool(getattr(person, "_was_near_shelf_prev", False))
    if is_near_shelf and not was_near:
        person.shelf_visit_count = int(getattr(person, "shelf_visit_count", 0) or 0) + 1
    person._was_near_shelf_prev = is_near_shelf

    # --- Real hand -> object association (Dual-hand simultaneous support) ---
    person.held_objects = associate_both_hands(left_wrist, right_wrist, detected_objects, person.bbox)
    person.held_object = person.held_objects.get("right") or person.held_objects.get("left") or associate_hand_object(left_wrist, right_wrist, detected_objects, person.bbox)
    person.object_interaction = person.held_object is not None
    _update_product_state(person, is_near_shelf)

    if person.putback_grace_frames > 0:
        person.putback_grace_frames -= 1

    # --- Sustained interaction: CONSECUTIVE-frame streak, with reset ---
    # (Fixes the previous bug where this counter only ever grew and once a
    # person lingered long enough near the shelf, `sustained_interaction`
    # could never become False again for the rest of the session.)
    signal_now = is_near_shelf or is_hand_near
    if signal_now:
        person.shelf_interaction_frames += 1
        person.away_from_shelf_streak = 0
    else:
        person.away_from_shelf_streak += 1
        if person.away_from_shelf_streak >= cfg.INTERACTION_RESET_FRAMES:
            person.shelf_interaction_frames = 0

    if is_hand_near:
        person.hand_near_frames += 1

    try:
        person.update_dwell()
    except Exception:
        pass

    person.sustained_interaction = person.shelf_interaction_frames >= cfg.INTERACTION_MIN_FRAMES

    # --- Movement away from shelf after a sustained interaction ---
    # This is the weaker, generic fallback signal (no confirmed held
    # object). PRODUCT_MOVED_AWAY, set by _update_product_state, is the
    # stronger signal used when we actually saw an object leave with them.
    if (
        person.sustained_interaction
        and not signal_now
        and person.pre_interaction_center is not None
        and center is not None
    ):
        dist_moved = euclidean(center, person.pre_interaction_center)
        if dist_moved > 50:
            person.moved_away_after_interaction = True

    if not is_near_shelf and person.shelf_interaction_frames == 0:
        person.pre_interaction_center = center
        # Fully disengaged and no active product interaction — clear the
        # "moved away" flag so it can't stay stuck true forever (this was
        # the other half of the old bug: this flag never used to reset).
        if person.product_state == PRODUCT_NONE:
            person.moved_away_after_interaction = False

    # --- Compute raw score for this frame ---
    raw_score, components = compute_suspicion_score(person)

    # --- Apply de-escalation for a confirmed put-back (strong signal) ---
    just_returned = person.product_state == PRODUCT_RETURNED
    if just_returned:
        raw_score = min(raw_score, person.suspicion_score * cfg.PUTBACK_SCORE_MULTIPLIER)

    # --- Score smoothing: rise immediately, decay gradually ---
    # This is what gives the score hysteresis instead of either flickering
    # frame-to-frame or (the old bug) getting stuck at its historical peak
    # forever. Normal behavior (walking away empty-handed, no repeat
    # pattern) brings the score back down gradually over several frames.
    # A CONFIRMED put-back is deliberately exempt from that gradual floor —
    # it is strong, unambiguous negative evidence and is allowed to drop
    # the score immediately rather than trickling down at the same slow
    # rate as passive decay.
    if raw_score >= person.suspicion_score:
        person.suspicion_score = raw_score
    elif just_returned:
        person.suspicion_score = raw_score
    else:
        person.suspicion_score = max(raw_score, person.suspicion_score - cfg.SCORE_DECAY_PER_FRAME)
    person.score_components = components
    score = person.suspicion_score

    # --- State machine ---
    if score < 0.40:
        new_state = STATE_NORMAL
    elif score < fp_learner.effective_threshold(cfg.SUSPICION_THRESHOLD):
        new_state = STATE_INTERACTION if signal_now else STATE_NEAR_SHELF
    else:
        if (
            person.state == STATE_SUSPICIOUS
            and person.state_frame_count >= cfg.SUSPICIOUS_MIN_FRAMES
            and (now - person.last_alert_time) > cfg.ALERT_COOLDOWN
        ):
            new_state = STATE_ALERTED
        else:
            new_state = STATE_SUSPICIOUS

    person.update_state(new_state)

    # --- Push frame to history ---
    person.push_frame(
        FrameRecord(
            timestamp=now,
            bbox=person.bbox,
            center=center,
            left_wrist=left_wrist,
            right_wrist=right_wrist,
            near_shelf=is_near_shelf,
            hand_near_shelf=is_hand_near,
            object_detected=person.object_interaction,
            state=person.state,
            suspicion_score=score,
        )
    )


def should_trigger_alert(person: PersonRecord) -> bool:
    """
    Return True if this person should trigger a new alert right now.
    Enforces cooldown and debounce.
    """
    if person.state != STATE_ALERTED:
        return False
    now = time.time()
    return (now - person.last_alert_time) >= config.CFG.ALERT_COOLDOWN


def score_label(score: float) -> str:
    """Human-readable label for a suspicion score."""
    threshold = fp_learner.effective_threshold(config.CFG.SUSPICION_THRESHOLD)
    if score < 0.40:
        return "NORMAL"
    elif score < threshold:
        return "INTERACTION"
    else:
        return "POTENTIALLY SUSPICIOUS"


def explain_alert(person: PersonRecord) -> List[str]:
    """
    Build a short, human-readable, ordered list of WHY this person's score
    is elevated — explainable AI rather than a bare "SUSPICIOUS = TRUE".
    """
    reasons: List[str] = []
    c = person.score_components or {}
    if "hand_proximity" in c or "shelf_proximity" in c:
        reasons.append("Person interacted with the shelf area")
    if "object_interaction" in c and person.held_object:
        reasons.append(
            f"Hand ({person.held_object['hand']}) near a detected "
            f"{person.held_object['class']} ({person.held_object['distance']}px)"
        )
    if "sustained_interaction" in c:
        reasons.append("Interaction lasted several consecutive seconds")
    if "confirmed_removal" in c:
        reasons.append("Item tracked leaving the shelf region while in-hand, and person moved away")
    elif "movement_away" in c:
        reasons.append("Person moved away from the shelf after interacting")
    if "repeated_pattern" in c:
        reasons.append("Repeated high-score pattern over recent frames")
    if not reasons:
        reasons.append("Elevated behavior score based on recent activity")
    return reasons
