"""
utils/harmful.py — Hardened security screening for potentially harmful items.

COCO supports: knife, scissors, baseball bat (and similar sports gear).
Firearms need the optional weapon_model.pt.

Every flag is POTENTIAL only — HUMAN VERIFICATION REQUIRED.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

COCO_HARMFUL: Set[str] = {
    "knife", "scissors", "baseball bat",
}

WEAPON_LABELS: Set[str] = {
    "gun", "pistol", "handgun", "rifle", "firearm", "weapon", "weapons",
    "knife", "scissors", "bat", "baseball bat", "baseball_bat", "stick",
    "machete", "revolver", "shotgun", "pistol_gun", "hand_gun",
    "axe", "hatchet", "metal_rod", "metal rod", "danda", "blade",
}

# Substring keywords — catches label variants like "baseball_bat_v2",
# "hand_gun", "metal-rod", etc. without needing an exact-match entry above.
_HARMFUL_SUBSTRINGS: Tuple[str, ...] = (
    "gun", "pistol", "rifle", "firearm", "weapon", "knife", "machete",
    "revolver", "shotgun", "axe", "hatchet", "bat", "rod", "danda", "blade",
)

# Also load the project's own curated harmful-class list from
# dataset/class_names.json when available, so the two stay in sync
# automatically (e.g. if new classes are added to the taxonomy later)
# instead of silently drifting apart from the hardcoded sets above.
_PROJECT_HARMFUL: Set[str] = set()
try:
    _cn_path = Path(__file__).resolve().parents[1] / "dataset" / "class_names.json"
    if _cn_path.exists():
        _data = json.loads(_cn_path.read_text())
        _PROJECT_HARMFUL = {
            str(c).strip().lower().replace("-", "_")
            for c in (_data.get("harmful_classes") or [])
        }
except Exception:
    _PROJECT_HARMFUL = set()


def is_harmful_class(name: str) -> bool:
    n = (name or "").strip().lower().replace("-", "_")
    if not n:
        return False
    if n in _PROJECT_HARMFUL:
        return True
    if n.replace("_", " ") in COCO_HARMFUL or n in WEAPON_LABELS or n.replace("_", " ") in WEAPON_LABELS:
        return True
    # Token-based match (not raw substring) — avoids false positives like
    # "product_box" accidentally containing "rod", or "combat" containing
    # "bat". Each underscore/space-separated token must equal a keyword.
    tokens = set(n.replace(" ", "_").split("_"))
    if tokens & set(_HARMFUL_SUBSTRINGS):
        return True
    return False


def _iou(a: list, b: list) -> float:
    try:
        ax1, ay1, ax2, ay2 = map(float, a[:4])
        bx1, by1, bx2, by2 = map(float, b[:4])
    except Exception:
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


def merge_hits(hits: List[dict], iou_thr: float = 0.5) -> List[dict]:
    """NMS-style merge of overlapping harmful detections (keep highest conf)."""
    hits = sorted(hits, key=lambda h: float(h.get("conf") or 0), reverse=True)
    kept: List[dict] = []
    for h in hits:
        bb = h.get("bbox")
        if not bb:
            kept.append(h)
            continue
        if any(_iou(bb, k.get("bbox") or [0, 0, 0, 0]) >= iou_thr for k in kept):
            continue
        kept.append(h)
    return kept


def scan_detections(objects: List[dict], min_conf: float = 0.25) -> List[Dict[str, Any]]:
    hits = []
    for o in objects or []:
        cls = o.get("class") or o.get("cls") or ""
        conf = float(o.get("conf") or 0)
        if conf < min_conf:
            continue
        if is_harmful_class(str(cls)):
            hits.append({
                "class": cls,
                "conf": conf,
                "bbox": o.get("bbox"),
                "track_id": o.get("track_id"),
                "in_hand": False,
            })
    return merge_hits(hits)


def mark_in_hand(
    hits: List[dict],
    person_bboxes: List[list],
    expand: float = 0.35,
) -> List[dict]:
    """If harmful bbox overlaps a person box, mark in_hand (higher priority).

    This is a coarse whole-body fallback (no keypoints available) — use
    `mark_in_hand_by_wrist` instead whenever pose keypoints are available,
    since it can also say WHICH hand (left/right) is holding the item.
    Hits already confirmed by the wrist pass (in_hand already True) are
    left untouched here, so this never double-boosts their confidence.
    """
    for h in hits:
        if h.get("in_hand"):
            continue
        bb = h.get("bbox")
        if not bb:
            continue
        for pb in person_bboxes or []:
            if not pb or len(pb) < 4:
                continue
            # expand person box
            x1, y1, x2, y2 = map(float, pb[:4])
            w, hgt = x2 - x1, y2 - y1
            pb2 = [x1 - w * expand, y1 - hgt * expand, x2 + w * expand, y2 + hgt * expand]
            if _iou(bb, pb2) > 0.05:
                h["in_hand"] = True
                h["hand"] = h.get("hand")  # unknown side — whole-body overlap only
                h["conf"] = min(0.99, float(h.get("conf") or 0) + 0.08)
                break
    return hits


def _bbox_nearest_point_dist(bbox: list, point: Tuple[float, float]) -> float:
    """Euclidean distance from `point` to the nearest edge/corner of bbox."""
    x1, y1, x2, y2 = map(float, bbox[:4])
    px, py = float(point[0]), float(point[1])
    cx = min(max(px, x1), x2)
    cy = min(max(py, y1), y2)
    dx, dy = px - cx, py - cy
    return (dx * dx + dy * dy) ** 0.5


def mark_in_hand_by_wrist(
    hits: List[dict],
    persons: List[dict],
    proximity_px: float = 90.0,
) -> List[dict]:
    """
    Precise "which hand" check using pose keypoints instead of coarse
    whole-body bbox overlap.

    Args:
        hits: output of scan_detections() — harmful-object hits.
        persons: list of dicts, each with:
            "track_id": int
            "left_wrist": (x, y) | None
            "right_wrist": (x, y) | None
        proximity_px: max wrist-to-bbox distance to count as "in hand".

    Returns the same hits list, each augmented with:
        in_hand: bool
        hand: "left" | "right" | None
        held_by_track_id: int | None
        wrist_distance_px: float | None

    Falls back cleanly (in_hand stays False, hand stays None) for any
    hit where no wrist is close enough — it does NOT guess based on
    body-box overlap alone, so it won't claim a hand is holding
    something just because the item is near the torso.
    """
    for h in hits:
        bb = h.get("bbox")
        if not bb:
            continue
        best_hand, best_track, best_dist = None, None, None
        for p in persons or []:
            tid = p.get("track_id")
            for hand_name in ("left", "right"):
                wrist = p.get(f"{hand_name}_wrist")
                if wrist is None:
                    continue
                dist = _bbox_nearest_point_dist(bb, wrist)
                if dist > proximity_px:
                    continue
                if best_dist is None or dist < best_dist:
                    best_dist, best_hand, best_track = dist, hand_name, tid
        if best_hand is not None:
            h["in_hand"] = True
            h["hand"] = best_hand
            h["held_by_track_id"] = best_track
            h["wrist_distance_px"] = round(best_dist, 1)
            # Wrist-confirmed detections are more trustworthy than a bare
            # bbox overlap, so nudge confidence up (capped) — same idea as
            # the whole-body fallback above, but earned with real evidence.
            h["conf"] = min(0.99, float(h.get("conf") or 0) + 0.12)
        else:
            h.setdefault("hand", None)
            h.setdefault("held_by_track_id", None)
            h.setdefault("wrist_distance_px", None)
    return hits


def should_trigger_harmful_alert(
    last_alert_ts: float,
    now_ts: Optional[float] = None,
    cooldown: Optional[float] = None,
) -> bool:
    """
    Return True if the harmful-object alert cooldown has elapsed since `last_alert_ts`.
    Reads `config.CFG.HARMFUL_ALERT_COOLDOWN` (default 6.0s) dynamically when `cooldown` is None.
    """
    import time
    import config

    now_val = time.time() if now_ts is None else float(now_ts)
    cd_val = (
        float(getattr(config.CFG, "HARMFUL_ALERT_COOLDOWN", 6.0))
        if cooldown is None
        else float(cooldown)
    )
    if last_alert_ts <= 0.0:
        return True
    return (now_val - float(last_alert_ts)) >= cd_val

