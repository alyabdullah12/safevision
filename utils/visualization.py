"""
utils/visualization.py — All OpenCV drawing routines.

Draws:
  - Person bounding boxes + labels
  - Pose skeleton + keypoints
  - Shelf / product ROI
  - Detected objects
  - Debug overlay (per person)
  - Live dashboard (sidebar panel)
  - Alert banner
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from config import (
    SHOW_BBOXES,
    SHOW_KEYPOINTS,
    SHOW_OBJECTS,
    SHOW_SKELETON,
)
from utils.pose import SKELETON_EDGES
from utils.tracking import (
    PersonRecord,
    PRODUCT_HELD,
    PRODUCT_MOVED_AWAY,
    PRODUCT_POSSIBLE_PICKUP,
    PRODUCT_RETURNED,
    STATE_ALERTED,
    STATE_INTERACTION,
    STATE_NEAR_SHELF,
    STATE_NORMAL,
    STATE_SUSPICIOUS,
)
# Import spatial helper for debug overlay (avoids repeated lazy imports in the hot path)
from utils.behavior import distance_to_roi

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLOR_NORMAL = (100, 200, 100)          # green
COLOR_NEAR_SHELF = (0, 200, 255)        # yellow-ish
COLOR_INTERACTION = (0, 165, 255)       # orange
COLOR_SUSPICIOUS = (0, 60, 255)         # red-orange
COLOR_ALERTED = (0, 0, 230)            # bright red
COLOR_SHELF_ROI = (255, 200, 0)         # cyan-gold
COLOR_SKELETON = (200, 200, 200)        # light grey
COLOR_KP = (50, 255, 255)              # yellow
COLOR_OBJECT = (180, 255, 50)          # lime green
COLOR_DASHBOARD_BG = (20, 20, 20)      # near-black
COLOR_WHITE = (255, 255, 255)
COLOR_GREY = (160, 160, 160)
COLOR_ALERT_RED = (0, 0, 200)

DASHBOARD_WIDTH = 320   # pixels — sidebar width


def _state_color(state: str) -> Tuple[int, int, int]:
    return {
        STATE_NORMAL: COLOR_NORMAL,
        STATE_NEAR_SHELF: COLOR_NEAR_SHELF,
        STATE_INTERACTION: COLOR_INTERACTION,
        STATE_SUSPICIOUS: COLOR_SUSPICIOUS,
        STATE_ALERTED: COLOR_ALERTED,
    }.get(state, COLOR_NORMAL)


def _text(
    img: np.ndarray,
    text: str,
    pos: Tuple[int, int],
    color=COLOR_WHITE,
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Shelf ROI
# ---------------------------------------------------------------------------

def draw_shelf_roi(frame: np.ndarray) -> None:
    """Draw the shelf / product area ROI on the frame (supports multiple zones and slice-only alpha blend)."""
    h_img, w_img = frame.shape[:2]
    zones = []
    if getattr(config.CFG, "MULTI_ZONE_ENABLED", False):
        zones = getattr(config.CFG, "ZONES", []) or []
    if not zones:
        if hasattr(config.CFG, "get_scaled_shelf_roi"):
            sx1, sy1, sx2, sy2 = config.CFG.get_scaled_shelf_roi(frame_w=w_img, frame_h=h_img)
        else:
            sx1, sy1, sx2, sy2 = config.CFG.SHELF_X1, config.CFG.SHELF_Y1, config.CFG.SHELF_X2, config.CFG.SHELF_Y2
        zones = [{
            "name": "SHELF / PRODUCT AREA",
            "roi": [sx1, sy1, sx2, sy2],
            "color": COLOR_SHELF_ROI
        }]

    for z in zones:
        roi = z.get("roi")
        if not roi or len(roi) < 4:
            continue
        zx1 = max(0, min(w_img - 2, int(roi[0])))
        zy1 = max(0, min(h_img - 2, int(roi[1])))
        zx2 = max(zx1 + 2, min(w_img, int(roi[2])))
        zy2 = max(zy1 + 2, min(h_img, int(roi[3])))
        zcolor = tuple(z.get("color", COLOR_SHELF_ROI))

        # Fast slice-only alpha tint (avoids copying and blending the entire 640x480 frame)
        sub = frame[zy1:zy2, zx1:zx2]
        if sub.size > 0:
            tint = np.full_like(sub, zcolor, dtype=np.uint8)
            cv2.addWeighted(tint, 0.07, sub, 0.93, 0, sub)

        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), zcolor, 2)
        zname = str(z.get("name", "ZONE")).upper()
        label_y = max(zy1 - 8, 14)
        _text(frame, zname, (zx1 + 4, label_y), zcolor, 0.55, 2)


# ---------------------------------------------------------------------------
# Person drawing
# ---------------------------------------------------------------------------

def draw_person(frame: np.ndarray, person: PersonRecord, highlight: bool = False) -> None:
    """Draw bounding box, label, skeleton, keypoints for one person.

    `highlight` marks this as the operator-selected / primary person (e.g.
    the one the AI Detection Info side panel is currently describing) with
    a brighter, thicker box so the camera and the panel visibly agree on
    who is being reported on.
    """
    color = _state_color(person.state)

    # Bounding box
    if SHOW_BBOXES and person.bbox is not None:
        try:
            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            box_thickness = 3 if highlight else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
            if highlight:
                # Bright corner ticks — a light-touch "this is the selected
                # person" cue that doesn't obscure the picture.
                tick = max(10, (x2 - x1) // 8)
                for cx, cy, dx, dy in (
                    (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
                ):
                    cv2.line(frame, (cx, cy), (cx + dx * tick, cy), (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy), (cx, cy + dy * tick), (0, 255, 255), 2, cv2.LINE_AA)

            # Facial Expression Recognition label & badge
            expr = getattr(person, "expression", "NEUTRAL") or "NEUTRAL"
            expr_conf = getattr(person, "expression_conf", 0.0) or 0.0
            expr_colors = {
                "HAPPY": (50, 205, 50),
                "SURPRISE": (255, 215, 0),
                "NEUTRAL": (200, 200, 200),
                "SAD": (220, 140, 50),
                "ANGRY": (0, 60, 255),
                "FEAR": (180, 50, 200),
                "DISGUST": (50, 150, 150),
            }
            ecolor = expr_colors.get(expr.upper(), (200, 200, 200))

            # ── Dedicated Full-Face Bounding Box & Feature Landmarks ──
            face_box = getattr(person, "face_bbox", None)
            face_anchor_top = y1
            face_anchor_x = x1
            if face_box is not None and len(face_box) == 4:
                try:
                    fx1, fy1, fx2, fy2 = [int(v) for v in face_box]
                    # Glowing Cyan face border
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 225, 0), 2)
                    # Corner brackets for futuristic biometric scan aesthetic
                    ftick = max(6, (fx2 - fx1) // 5)
                    for fcx, fcy, fdx, fdy in (
                        (fx1, fy1, 1, 1), (fx2, fy1, -1, 1), (fx1, fy2, 1, -1), (fx2, fy2, -1, -1)
                    ):
                        cv2.line(frame, (fcx, fcy), (fcx + fdx * ftick, fcy), (0, 255, 255), 2, cv2.LINE_AA)
                        cv2.line(frame, (fcx, fcy), (fcx, fcy + fdy * ftick), (0, 255, 255), 2, cv2.LINE_AA)
                    
                    # Draw facial feature landmark dots (eyes, nose, mouth corners)
                    lms = getattr(person, "face_landmarks", None) or []
                    for lpt in lms:
                        if len(lpt) >= 2:
                            cv2.circle(frame, (int(lpt[0]), int(lpt[1])), 3, (0, 255, 255), -1, cv2.LINE_AA)
                            cv2.circle(frame, (int(lpt[0]), int(lpt[1])), 4, (0, 140, 255), 1, cv2.LINE_AA)
                    
                    face_anchor_top = fy1
                    face_anchor_x = fx1
                except Exception:
                    pass

            # Label: Person ID + state + facial expression (visible on camera)
            try:
                spd_val = float(person.motion_speed_px_s()) if hasattr(person, "motion_speed_px_s") else 0.0
            except Exception:
                spd_val = 0.0
            from utils.object_tracking import speed_label as _spd_lbl
            spd_txt = _spd_lbl(spd_val)
            try:
                _b_mm = person.movement_metrics() if hasattr(person, "movement_metrics") else {}
                _b_arr = _b_mm.get("direction_arrow", "•")
            except Exception:
                _b_arr = "•"
            try:
                _h_mm = person.hand_movement_metrics() if hasattr(person, "hand_movement_metrics") else {}
                _lw_arr = _h_mm.get("left", {}).get("direction_arrow", "•")
                _rw_arr = _h_mm.get("right", {}).get("direction_arrow", "•")
            except Exception:
                _lw_arr = _rw_arr = "•"

            label1 = f"Person #{person.track_id:02d} | {person.state} | {expr.upper()}"
            label2 = f"Body: {_b_arr} {spd_txt} | Hands: L{_lw_arr} R{_rw_arr} | Score: {person.suspicion_score:.2f}"
            (lw1, lh1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            (lw2, lh2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            box_w = max(lw1, lw2) + 8
            box_h = lh1 + lh2 + 14
            top = max(0, y1 - box_h)
            cv2.rectangle(frame, (x1, top), (x1 + box_w, y1), color, -1)
            _text(frame, label1, (x1 + 4, top + lh1 + 2), (0, 0, 0), 0.55, 1)
            _text(frame, label2, (x1 + 4, top + lh1 + lh2 + 6), (0, 0, 0), 0.48, 1)

            # Floating Expression Badge directly anchored above face
            expr_badge_text = f"FACE: {expr.upper()} ({expr_conf:.0f}%)" if expr_conf > 0 else f"FACE: {expr.upper()}"
            (ebw, ebh), _ = cv2.getTextSize(expr_badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            eb_top = max(2, face_anchor_top - ebh - 8)
            eb_left = max(2, face_anchor_x)
            cv2.rectangle(frame, (eb_left, eb_top), (eb_left + ebw + 14, eb_top + ebh + 8), (15, 15, 15), -1)
            cv2.rectangle(frame, (eb_left, eb_top), (eb_left + ebw + 14, eb_top + ebh + 8), ecolor, 2)
            cv2.putText(frame, expr_badge_text, (eb_left + 7, eb_top + ebh + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ecolor, 2, cv2.LINE_AA)

            # Suspicion score bar under bbox
            bar_w = max(1, x2 - x1)
            filled = int(bar_w * max(0.0, min(1.0, person.suspicion_score)))
            cv2.rectangle(frame, (x1, y2), (x2, y2 + 8), (60, 60, 60), -1)
            cv2.rectangle(frame, (x1, y2), (x1 + filled, y2 + 8), color, -1)
        except (ValueError, TypeError):
            pass

    # Skeleton
    if SHOW_SKELETON and person.keypoints is not None:
        _draw_skeleton(frame, person.keypoints)

    # Keypoints
    if SHOW_KEYPOINTS and person.keypoints is not None:
        _draw_keypoints(frame, person.keypoints)

    # Wrist markers, motion trails, and directional velocity arrows
    try:
        hand_metrics = person.hand_movement_metrics() if hasattr(person, "hand_movement_metrics") else {}
    except Exception:
        hand_metrics = {}

    for wrist, side, label, wcolor in [
        (person.left_wrist, "left", "LW", (255, 230, 0)),    # Neon Cyan/Yellow for Left Wrist
        (person.right_wrist, "right", "RW", (0, 255, 128)),  # Neon Emerald for Right Wrist
    ]:
        if wrist:
            hm = hand_metrics.get(side, {})
            trail = hm.get("trail", [])
            # Draw fading motion trail of past wrist points
            if trail and len(trail) >= 2:
                for t_idx in range(1, len(trail)):
                    pt_prev = (int(trail[t_idx - 1][0]), int(trail[t_idx - 1][1]))
                    pt_curr = (int(trail[t_idx][0]), int(trail[t_idx][1]))
                    alpha = (t_idx + 1) / len(trail)
                    t_thick = 1 if alpha < 0.5 else 2
                    cv2.line(frame, pt_prev, pt_curr, wcolor, t_thick, cv2.LINE_AA)
                    cv2.circle(frame, pt_curr, max(2, int(alpha * 4)), wcolor, -1, cv2.LINE_AA)

            # Main wrist joint marker
            joint_color = (0, 100, 255) if person.hand_near_shelf else wcolor
            cv2.circle(frame, wrist, 7, (20, 20, 20), -1)
            cv2.circle(frame, wrist, 6, joint_color, -1, cv2.LINE_AA)
            cv2.circle(frame, wrist, 8, (255, 255, 255), 1, cv2.LINE_AA)

            # Directional motion arrow when moving
            dir_text = hm.get("direction", "STATIONARY")
            arrow_icon = hm.get("direction_arrow", "•")
            vec = hm.get("vector", (0, 0))
            
            if dir_text != "STATIONARY" and (abs(vec[0]) > 4 or abs(vec[1]) > 4):
                import math
                v_len = math.hypot(vec[0], vec[1])
                if v_len > 0:
                    scale = min(50.0, max(28.0, v_len * 1.2)) / v_len
                    tip_x = int(wrist[0] + vec[0] * scale)
                    tip_y = int(wrist[1] + vec[1] * scale)
                    cv2.arrowedLine(frame, wrist, (tip_x, tip_y), (0, 255, 255), 3, tipLength=0.35)

            # Wrist label with direction and arrow
            if dir_text != "STATIONARY":
                disp_lbl = f"{label} {arrow_icon} {dir_text.replace('MOVING_', '')}"
            else:
                disp_lbl = f"{label} •"
                
            (tw, th), _ = cv2.getTextSize(disp_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (wrist[0] + 8, wrist[1] - th - 3), (wrist[0] + 12 + tw, wrist[1] + 3), (15, 15, 15), -1)
            cv2.rectangle(frame, (wrist[0] + 8, wrist[1] - th - 3), (wrist[0] + 12 + tw, wrist[1] + 3), joint_color, 1)
            cv2.putText(frame, disp_lbl, (wrist[0] + 10, wrist[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, joint_color, 1, cv2.LINE_AA)

    # Hand -> object association lines (supports simultaneous dual-hand objects)
    held_map = getattr(person, "held_objects", None) or {}
    items_to_draw = []
    if held_map.get("left"):
        items_to_draw.append((person.left_wrist, held_map["left"]))
    if held_map.get("right"):
        items_to_draw.append((person.right_wrist, held_map["right"]))
    if not items_to_draw and person.held_object:
        hand_pt = person.left_wrist if person.held_object.get("hand") == "left" else person.right_wrist
        items_to_draw.append((hand_pt, person.held_object))

    for h_pt, h_obj in items_to_draw:
        obj_bbox = h_obj.get("bbox")
        if h_pt and obj_bbox:
            try:
                ox1, oy1, ox2, oy2 = [int(v) for v in obj_bbox]
                obj_center = ((ox1 + ox2) // 2, (oy1 + oy2) // 2)
                cv2.line(frame, h_pt, obj_center, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 215, 255), 2)
            except (TypeError, ValueError):
                pass

    if person.product_state and person.product_state != "NONE" and person.bbox is not None:
        try:
            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            state_color = {
                PRODUCT_POSSIBLE_PICKUP: (0, 200, 255),
                PRODUCT_HELD: (0, 165, 255),
                PRODUCT_MOVED_AWAY: (0, 60, 255),
                PRODUCT_RETURNED: (100, 220, 100),
            }.get(person.product_state, COLOR_WHITE)
            _text(frame, person.product_state.replace("_", " "), (x1, y2 + 22), state_color, 0.5, 2)
        except (TypeError, ValueError):
            pass


BODY_SKELETON_EDGES = [
    (5, 6),    # Left Shoulder - Right Shoulder
    (5, 7),    # Left Shoulder - Left Elbow
    (7, 9),    # Left Elbow - Left Wrist
    (6, 8),    # Right Shoulder - Right Elbow
    (8, 10),   # Right Elbow - Right Wrist
    (5, 11),   # Left Shoulder - Left Hip
    (6, 12),   # Right Shoulder - Right Hip
    (11, 12),  # Left Hip - Right Hip
    (11, 13),  # Left Hip - Left Knee
    (13, 15),  # Left Knee - Left Ankle
    (12, 14),  # Right Hip - Right Knee
    (14, 16),  # Right Knee - Right Ankle
]


def _draw_skeleton(frame: np.ndarray, keypoints) -> None:
    try:
        kp = np.array(keypoints)
        for i, j in SKELETON_EDGES:
            if kp.shape[0] > max(i, j):
                x1, y1 = int(kp[i, 0]), int(kp[i, 1])
                x2, y2 = int(kp[j, 0]), int(kp[j, 1])
                conf_i = float(kp[i, 2]) if kp.shape[1] >= 3 else 1.0
                conf_j = float(kp[j, 2]) if kp.shape[1] >= 3 else 1.0
                if conf_i > 0.3 and conf_j > 0.3 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                    cv2.line(frame, (x1, y1), (x2, y2), COLOR_SKELETON, 1, cv2.LINE_AA)
    except (TypeError, ValueError, IndexError):
        pass


def _draw_body_skeleton(frame: np.ndarray, keypoints) -> None:
    """Draws skeleton from shoulders down with high-visibility neon cyber green lines."""
    try:
        kp = np.array(keypoints)
        for i, j in BODY_SKELETON_EDGES:
            if kp.shape[0] > max(i, j):
                x1, y1 = int(kp[i, 0]), int(kp[i, 1])
                x2, y2 = int(kp[j, 0]), int(kp[j, 1])
                conf_i = float(kp[i, 2]) if kp.shape[1] >= 3 else 1.0
                conf_j = float(kp[j, 2]) if kp.shape[1] >= 3 else 1.0
                if conf_i > 0.25 and conf_j > 0.25 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                    cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 157), 2, cv2.LINE_AA)
    except (TypeError, ValueError, IndexError):
        pass


def _draw_keypoints(frame: np.ndarray, keypoints) -> None:
    try:
        kp = np.array(keypoints)
        for i in range(kp.shape[0]):
            x, y = int(kp[i, 0]), int(kp[i, 1])
            conf = float(kp[i, 2]) if kp.shape[1] >= 3 else 1.0
            if conf > 0.3 and x > 0 and y > 0:
                cv2.circle(frame, (x, y), 3, COLOR_KP, -1)
    except (TypeError, ValueError, IndexError):
        pass


def _draw_body_keypoints(frame: np.ndarray, keypoints) -> None:
    """Draws only body joints (keypoints 5..16: shoulders, elbows, wrists, hips, knees, ankles).
    Explicitly EXCLUDES head/face keypoints (0..4: nose, eyes, ears) so Screen 02 never has facial dots.
    """
    try:
        kp = np.array(keypoints)
        for i in range(5, min(17, kp.shape[0])):
            x, y = int(kp[i, 0]), int(kp[i, 1])
            conf = float(kp[i, 2]) if kp.shape[1] >= 3 else 1.0
            if conf > 0.25 and x > 0 and y > 0:
                cv2.circle(frame, (x, y), 5, (20, 20, 20), -1)
                cv2.circle(frame, (x, y), 4, (0, 255, 157), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)
    except (TypeError, ValueError, IndexError):
        pass


# ---------------------------------------------------------------------------
# Object detections
# ---------------------------------------------------------------------------

def draw_objects(
    frame: np.ndarray,
    objects: list,
    motion_by_id: Optional[dict] = None,
    selected_id: Optional[int] = None,
) -> None:
    if not getattr(config.CFG, "SHOW_OBJECTS", True):
        return
    if getattr(config.CFG, "CLEAN_CAMERA_FEED", False):
        return
    from utils.object_info import format_class_name
    for obj in objects:
        try:
            x1, y1, x2, y2 = [int(v) for v in obj["bbox"]]
            tid = obj.get("track_id")
            display_name = format_class_name(obj.get("class", ""))
            conf = obj.get("conf", 0.0)
            ent = motion_by_id.get(tid) if motion_by_id and tid is not None else None
            is_sel = selected_id is not None and tid is not None and int(tid) == int(selected_id)
            color = (0, 255, 255) if is_sel else COLOR_OBJECT
            thickness = 3 if is_sel else 1
            if ent is not None:
                from utils.object_tracking import direction_arrow, speed_label
                spd = speed_label(getattr(ent, "speed_px_s", 0) or 0)
                spd_short = spd.split("·")[0].strip() if "·" in spd else spd
                label = f"{display_name} #{tid:02d} · {conf:.0%} {direction_arrow(ent.direction)} {spd_short}"
                # Trajectory for selected only
                if is_sel and getattr(ent, "history", None):
                    pts = [(int(h[1]), int(h[2])) for h in list(ent.history)[-12:]]
                    for i in range(1, len(pts)):
                        cv2.line(frame, pts[i - 1], pts[i], (0, 255, 255), 2, cv2.LINE_AA)
            else:
                label = f"{display_name} {conf:.0%}" if not tid else f"{display_name} #{tid:02d} · {conf:.0%}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            _text(frame, label, (x1, y1 - 4), color, 0.45)
        except (KeyError, TypeError, ValueError):
            pass


# ---------------------------------------------------------------------------
# Debug overlay
# ---------------------------------------------------------------------------

def draw_debug_overlay(frame: np.ndarray, person: PersonRecord) -> None:
    """Draw a per-person debug panel near their bounding box."""
    if not config.CFG.DEBUG or person.bbox is None:
        return
    try:
        x1, y1, x2, y2 = [int(v) for v in person.bbox]
    except (TypeError, ValueError):
        return

    lines = [
        f"ID: {person.track_id:02d}",
        f"State: {person.state}",
        f"Score: {person.suspicion_score:.2f}",
        f"Product: {person.product_state}",
    ]

    lw = person.left_wrist
    rw = person.right_wrist
    if lw:
        lines.append(f"L.Wrist->Shelf: {distance_to_roi(lw):.0f}px")
    if rw:
        lines.append(f"R.Wrist->Shelf: {distance_to_roi(rw):.0f}px")
    lines.append(f"Hand@Shelf: {'YES' if person.hand_near_shelf else 'no'}")
    if person.held_object:
        h = person.held_object
        from utils.object_info import format_class_name
        lines.append(f"Holding: {format_class_name(h.get('class', ''))} ({h['hand']}, {h['distance']:.0f}px)")
    else:
        lines.append("Holding: nothing")

    for k, v in person.score_components.items():
        sign = "+" if v >= 0 else ""
        lines.append(f"  {k}: {sign}{v:.2f}")

    panel_x = max(x2 + 4, 0)
    panel_y = y1
    line_h = 16
    panel_h = len(lines) * line_h + 8
    panel_w = 200

    # Keep panel on screen
    frame_h, frame_w = frame.shape[:2]
    if panel_x + panel_w > frame_w:
        panel_x = x1 - panel_w - 4
    if panel_y + panel_h > frame_h:
        panel_y = frame_h - panel_h - 4

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    for i, line in enumerate(lines):
        color = COLOR_ALERT_RED if "YES" in line else COLOR_WHITE
        _text(frame, line, (panel_x + 4, panel_y + (i + 1) * line_h), color, 0.4)


# ---------------------------------------------------------------------------
# Alert banner
# ---------------------------------------------------------------------------

def draw_alert_banner(frame: np.ndarray, persons_alerted: List[PersonRecord]) -> None:
    """Draw a prominent alert banner at the top of the frame."""
    if not persons_alerted:
        return

    banner_h = 55
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], banner_h), COLOR_ALERT_RED, -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    ids = ", ".join(f"ID {p.track_id:02d}" for p in persons_alerted)
    scores = ", ".join(f"{p.suspicion_score:.2f}" for p in persons_alerted)
    _text(frame, "⚠  POTENTIALLY SUSPICIOUS ACTIVITY — HUMAN VERIFICATION REQUIRED",
          (10, 22), COLOR_WHITE, 0.65, 2)
    _text(frame, f"Person(s): {ids}  |  Score(s): {scores}",
          (10, 46), (255, 200, 200), 0.55, 1)


# ---------------------------------------------------------------------------
# Live dashboard sidebar
# ---------------------------------------------------------------------------

def build_dashboard(
    frame_h: int,
    fps: float,
    inference_ms: float,
    persons: List[PersonRecord],
    total_detected: int,
    total_interactions: int,
    total_suspicious: int,
    total_alerts: int,
    session_start: float,
) -> np.ndarray:
    """
    Build and return a (frame_h × DASHBOARD_WIDTH) numpy image for the sidebar.
    """
    panel = np.full((frame_h, DASHBOARD_WIDTH, 3), COLOR_DASHBOARD_BG, dtype=np.uint8)

    def pt(text, x, y, color=COLOR_WHITE, scale=0.5, thick=1):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    def hline(y):
        cv2.line(panel, (8, y), (DASHBOARD_WIDTH - 8, y), (60, 60, 60), 1)

    y = 24
    pt("SMART DETECTION SYSTEM", 8, y, (80, 220, 255), 0.52, 2)
    y += 20
    pt("Retail Suspicious Activity Monitor", 8, y, COLOR_GREY, 0.38)
    y += 16
    hline(y); y += 12

    # Status
    pt(f"SYSTEM STATUS: RUNNING", 8, y, (80, 255, 80), 0.48, 1)
    y += 18
    pt(f"FPS: {fps:.1f}", 8, y, COLOR_WHITE, 0.48)
    pt(f"INFERENCE: {inference_ms:.1f} ms", 130, y, COLOR_WHITE, 0.48)
    y += 18
    pt(f"PEOPLE: {len(persons)}", 8, y, COLOR_WHITE, 0.48)
    pt(f"SYSTEM MODE: LIVE", 130, y, (80, 255, 80), 0.48)
    y += 14
    hline(y); y += 12

    # Tracked IDs
    pt("TRACKED IDs:", 8, y, COLOR_GREY, 0.45)
    y += 16
    if persons:
        row_x = 8
        for p in persons:
            color = _state_color(p.state)
            label = f"{p.track_id:02d}"
            cv2.rectangle(panel, (row_x, y - 12), (row_x + 30, y + 4), color, -1)
            cv2.putText(panel, label, (row_x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            row_x += 36
            if row_x > DASHBOARD_WIDTH - 36:
                row_x = 8
                y += 20
        y += 20
    else:
        pt("(none)", 16, y, COLOR_GREY, 0.42)
        y += 16

    hline(y); y += 12

    # Current alerts
    alerted = [p for p in persons if p.state == STATE_ALERTED]
    alert_color = COLOR_ALERT_RED if alerted else COLOR_GREY
    pt(f"CURRENT ALERTS: {len(alerted)}", 8, y, alert_color, 0.48, 2 if alerted else 1)
    y += 16
    hline(y); y += 12

    # Session statistics
    pt("SESSION STATISTICS:", 8, y, COLOR_GREY, 0.45)
    y += 16

    elapsed = time.time() - session_start
    mm, ss = divmod(int(elapsed), 60)
    hh, mm = divmod(mm, 60)

    stats = [
        ("Total People Detected", str(total_detected)),
        ("Currently Visible", str(len(persons))),
        ("Total Interactions", str(total_interactions)),
        ("Total Suspicious Events", str(total_suspicious)),
        ("Total Alerts", str(total_alerts)),
        ("Average FPS", f"{fps:.1f}"),
        ("Session Duration", f"{hh:02d}:{mm:02d}:{ss:02d}"),
    ]
    for label, value in stats:
        pt(label + ":", 8, y, COLOR_GREY, 0.40)
        pt(value, DASHBOARD_WIDTH - 10 - len(value) * 8, y, COLOR_WHITE, 0.44)
        y += 16
        if y > frame_h - 40:
            break

    hline(y + 4)

    # Footer
    footer_y = frame_h - 12
    pt("HUMAN VERIFICATION REQUIRED", 8, footer_y, (100, 100, 200), 0.38)

    return panel


# ---------------------------------------------------------------------------
# Specialized Tri-Screen Monitoring Drawing Routines
# ---------------------------------------------------------------------------

def _draw_speed_badge(frame: np.ndarray) -> None:
    """Draw a small top-right badge indicating frame pace mode."""
    try:
        speed_mode = str(getattr(config.CFG, "FRAME_SPEED_MODE", "full_slow") or "full_slow").lower()
        if speed_mode == "full_slow":
            txt = "PACE: FULL SLOW (2.5 FPS)"
            color = (0, 210, 255)
        elif speed_mode == "slow":
            txt = "PACE: SLOW (6 FPS)"
            color = (50, 220, 100)
        else:
            return
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        rx = frame.shape[1] - tw - 20
        if rx > 290:
            cv2.rectangle(frame, (rx - 6, 10), (rx + tw + 8, 38), (15, 20, 30), -1)
            cv2.rectangle(frame, (rx - 6, 10), (rx + tw + 8, 38), color, 1)
            cv2.putText(frame, txt, (rx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    except Exception:
        pass


def draw_face_monitor(frame: np.ndarray, persons: List[PersonRecord], selected_id: Optional[int] = None) -> None:
    """Screen 1 (Main Large Screen): Face Detection & Emotion Expressions only.
    
    Draws only face bounding boxes, corner scan ticks, facial landmark points,
    emotion badges (e.g. HAPPY 94%, NEUTRAL 78%), and confidence tags.
    Does NOT draw skeletons, shelf ROIs, or object boxes.
    """
    expr_colors = {
        "HAPPY": (50, 205, 50),
        "SURPRISE": (255, 215, 0),
        "NEUTRAL": (220, 220, 220),
        "SAD": (220, 140, 50),
        "ANGRY": (0, 60, 255),
        "FEAR": (180, 50, 200),
        "DISGUST": (50, 150, 150),
    }

    _draw_speed_badge(frame)

    face_count = 0
    for person in persons:
        face_box = getattr(person, "face_bbox", None)
        f_status = str(getattr(person, "face_status", "VALID") or "VALID").upper()
        vis_status = str(getattr(person, "visibility_status", "FULL_BODY") or "FULL_BODY").upper()

        if face_box is None or len(face_box) < 4:
            # Do NOT fabricate a fake face box on a person's torso/legs when their head is not visible!
            if person.bbox is not None and len(person.bbox) == 4:
                px1, py1, px2, py2 = [int(v) for v in person.bbox]
                status_tag = "FACE TOO SMALL" if f_status == "FACE_TOO_SMALL" else (
                    "PARTIAL BODY (NO FACE)" if vis_status == "PARTIAL_BODY" else "NO VISIBLE FACE"
                )
                lbl_nf = f"ID #{person.track_id:02d} | {status_tag}"
                (lw, lh), _ = cv2.getTextSize(lbl_nf, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                top = max(0, py1 - lh - 8)
                cv2.rectangle(frame, (px1, top), (px1 + lw + 10, py1), (25, 25, 35), -1)
                cv2.rectangle(frame, (px1, top), (px1 + lw + 10, py1), (0, 165, 255), 1)
                cv2.putText(frame, lbl_nf, (px1 + 5, py1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 185, 255), 1, cv2.LINE_AA)
            continue

        fx1, fy1, fx2, fy2 = [int(v) for v in face_box]
        face_count += 1
        expr = (getattr(person, "expression", "NEUTRAL") or "NEUTRAL").upper()
        raw_conf = float(getattr(person, "expression_conf", 0.0) or 0.0)
        # Fix 8500% bug: expression_conf from predict.py is already 0..100 scale
        expr_conf_pct = raw_conf * 100.0 if (0.0 < raw_conf <= 1.0) else raw_conf
        ecolor = expr_colors.get(expr, (200, 200, 200))

        # Cyan biometric scan box around face
        is_sel = (selected_id is not None and person.track_id == selected_id)
        border_color = (0, 255, 255) if is_sel else (255, 220, 0)
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), border_color, 2)

        # High-tech corner brackets
        tick = max(6, (fx2 - fx1) // 4)
        for cx, cy, dx, dy in ((fx1, fy1, 1, 1), (fx2, fy1, -1, 1), (fx1, fy2, 1, -1), (fx2, fy2, -1, -1)):
            cv2.line(frame, (cx, cy), (cx + dx * tick, cy), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * tick), (0, 255, 255), 2, cv2.LINE_AA)

        # Facial feature landmarks (eyes, nose, mouth)
        lms = getattr(person, "face_landmarks", None) or []
        for lpt in lms:
            if len(lpt) >= 2:
                cv2.circle(frame, (int(lpt[0]), int(lpt[1])), 3, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (int(lpt[0]), int(lpt[1])), 4, (0, 140, 255), 1, cv2.LINE_AA)

        # Emotion badge header above face (with quality indicator if low quality or uncertain)
        if f_status == "LOW_QUALITY":
            lbl = f"ID #{person.track_id:02d} | UNCERTAIN [LOW QUAL]"
            ecolor = (0, 185, 255)
        elif expr in ("UNCERTAIN", "NO_VISIBLE_FACE", "FACE_TOO_SMALL"):
            lbl = f"ID #{person.track_id:02d} | {expr.replace('_', ' ')}"
            ecolor = (0, 185, 255)
        else:
            lbl = f"ID #{person.track_id:02d} | {expr} {expr_conf_pct:.0f}%"
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, fy1 - lh - 8)
        cv2.rectangle(frame, (fx1, top), (fx1 + lw + 12, fy1), (20, 20, 20), -1)
        cv2.rectangle(frame, (fx1, top), (fx1 + lw + 12, fy1), ecolor, 1)
        cv2.putText(frame, lbl, (fx1 + 6, fy1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ecolor, 2, cv2.LINE_AA)

    if face_count == 0:
        cv2.putText(frame, "SCANNING FOR FACIAL FEATURES...", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 140, 160), 1, cv2.LINE_AA)
    return frame


def draw_body_monitor(frame: np.ndarray, persons: List[PersonRecord], selected_id: Optional[int] = None) -> None:
    """Screen 2 (Top Right Screen): Body Movement & Pose Analysis only.
    
    Draws pose skeletons (shoulders down), joint keypoints, wrist velocity trails,
    hand movement direction arrows, and speed in px/s.
    Strictly excludes facial keypoints (0..4), face boxes, emotion badges, shelf ROIs, or object boxes.
    """
    _draw_speed_badge(frame)

    from utils.object_tracking import speed_label as _spd_lbl

    body_count = 0
    for person in persons:
        body_count += 1
        is_sel = (selected_id is not None and person.track_id == selected_id)
        color = _state_color(person.state)

        # Draw Person Bounding Box
        if person.bbox is not None and len(person.bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if not is_sel else 3)

        # Draw Skeleton bones & Keypoints (BODY ONLY - KEYPOINTS 5..16, NO FACE DOTS)
        if getattr(person, "keypoints", None) is not None:
            _draw_body_skeleton(frame, person.keypoints)
            _draw_body_keypoints(frame, person.keypoints)

        # Hand Movement Metrics & Direction Arrows
        try:
            h_mm = person.hand_movement_metrics() if hasattr(person, "hand_movement_metrics") else {}
        except Exception:
            h_mm = {}

        left_wrist = person.left_wrist
        right_wrist = person.right_wrist
        lw_arr = h_mm.get("left", {}).get("direction_arrow", "•")
        rw_arr = h_mm.get("right", {}).get("direction_arrow", "•")
        lw_spd = h_mm.get("left", {}).get("speed_px_s", 0.0)
        rw_spd = h_mm.get("right", {}).get("speed_px_s", 0.0)

        # Draw directional velocity arrows at wrists
        if left_wrist is not None and len(left_wrist) >= 2:
            lx, ly = int(left_wrist[0]), int(left_wrist[1])
            cv2.circle(frame, (lx, ly), 6, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(frame, f"L {lw_arr} {lw_spd:.0f}", (lx + 8, ly - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        if right_wrist is not None and len(right_wrist) >= 2:
            rx, ry = int(right_wrist[0]), int(right_wrist[1])
            cv2.circle(frame, (rx, ry), 6, (255, 140, 0), -1, cv2.LINE_AA)
            cv2.putText(frame, f"R {rw_arr} {rw_spd:.0f}", (rx + 8, ry - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 140, 0), 1, cv2.LINE_AA)

        # Body motion & posture visibility status label
        try:
            spd_val = float(person.motion_speed_px_s()) if hasattr(person, "motion_speed_px_s") else 0.0
        except Exception:
            spd_val = 0.0
        spd_txt = _spd_lbl(spd_val)
        try:
            b_mm = person.movement_metrics() if hasattr(person, "movement_metrics") else {}
            b_arr = b_mm.get("direction_arrow", "•")
        except Exception:
            b_arr = "•"

        vis_tag = str(getattr(person, "visibility_status", "FULL_BODY") or "FULL_BODY").upper().replace("_", " ")
        posture_tag = str(getattr(person, "posture", "standing") or "standing").upper().replace("_", " ")
        if person.bbox is not None and len(person.bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            if posture_tag == vis_tag:
                pose_state_lbl = posture_tag
            else:
                pose_state_lbl = f"{vis_tag} · {posture_tag}"
            body_lbl = f"ID #{person.track_id:02d} | {pose_state_lbl} | {b_arr} {spd_txt} ({spd_val:.0f} px/s)"
            (bw, bh), _ = cv2.getTextSize(body_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            top_y = max(0, y1 - bh - 6)
            cv2.rectangle(frame, (x1, top_y), (x1 + bw + 8, max(bh + 6, y1)), (20, 20, 20), -1)
            lbl_col = (0, 185, 255) if ("PARTIAL" in posture_tag or "PARTIAL" in vis_tag) else (50, 255, 100)
            cv2.putText(frame, body_lbl, (x1 + 4, max(bh + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, lbl_col, 1, cv2.LINE_AA)

    if body_count == 0:
        cv2.putText(frame, "SCANNING FOR BODY POSE & MOVEMENT...", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 140, 160), 1, cv2.LINE_AA)
    return frame


def draw_security_monitor(
    frame: np.ndarray,
    persons: List[PersonRecord],
    detected_objects: list,
    harmful_hits: list,
    motion_by_id: dict,
    alerted_persons: List[PersonRecord],
    selected_id: Optional[int] = None,
) -> None:
    """Screen 3 (Bottom Right Screen): Suspicious Activity & Harmful Objects only.
    
    Draws Shelf ROI zones, detected retail items (phone, bottle, remote),
    in-hand association lines/tags, harmful item warnings, and alert banners.
    Does NOT draw face boxes, facial landmarks, or pose skeletons.
    """
    _draw_speed_badge(frame)

    # 1. Draw Shelf / Interaction ROI zones
    draw_shelf_roi(frame)

    # 2. Draw Detected Objects
    draw_objects(frame, detected_objects, motion_by_id, selected_id=selected_id)

    # 3. Harmful / Weapon / Danger Objects
    for h in harmful_hits:
        try:
            bb = h.get("bbox")
            if not bb or len(bb) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in bb]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            from utils.object_info import format_class_name
            lab = format_class_name(h.get("class", "item"))
            tag = "IN HAND" if h.get("in_hand") else "HARMFUL?"
            cv2.putText(frame, f"⚠ {tag} {lab}", (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2, cv2.LINE_AA)
        except Exception:
            pass

    if harmful_hits:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (0, 0, 180), -1)
        cv2.putText(frame, "POTENTIALLY HARMFUL ITEM — HUMAN VERIFICATION REQUIRED",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

    # 4. Draw Suspicious / Alerted Persons and In-Hand items (Bounding box + threat info only, NO face/skeleton)
    for person in persons:
        color = _state_color(person.state)
        if person.bbox is not None and len(person.bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in person.bbox]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            score = float(getattr(person, "suspicion_score", 0.0) or 0.0)
            held_obj = getattr(person, "held_object", None) or getattr(person, "object_in_hand", None)
            if isinstance(held_obj, dict) and held_obj.get("class"):
                hand_side = held_obj.get("hand", "")
                held_str = f"Held: {held_obj['class']}" + (f" ({hand_side})" if hand_side else "")
            elif held_obj:
                held_str = f"Held: {held_obj}"
            else:
                held_str = "Hands: Empty"
            sec_lbl = f"ID #{person.track_id:02d} | Suspicion: {score:.2f} | {held_str}"
            (sw, sh), _ = cv2.getTextSize(sec_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame, (x1, y1 - sh - 6), (x1 + sw + 8, y1), (20, 20, 20), -1)
            sec_color = (0, 0, 255) if score >= 0.65 else ((0, 200, 255) if score >= 0.40 else (0, 255, 100))
            cv2.putText(frame, sec_lbl, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, sec_color, 1, cv2.LINE_AA)

    # 5. Alert banner if any
    draw_alert_banner(frame, alerted_persons)

    if not detected_objects and not harmful_hits:
        cv2.putText(frame, "SCANNING FOR OBJECTS & THREATS...", (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 140, 160), 1, cv2.LINE_AA)
    return frame

