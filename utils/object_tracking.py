"""
utils/object_tracking.py — Generic object motion tracking (any YOLO class).

- Uses detector track IDs when available
- 3x3 zone grid from bbox center
- Smoothed direction / relative speed (px/s only — no fake m/s)
- Approaching / away require persistent area change (not one-frame noise)
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

DIR_LEFT = "MOVING_LEFT"
DIR_RIGHT = "MOVING_RIGHT"
DIR_UP = "MOVING_UP"
DIR_DOWN = "MOVING_DOWN"
DIR_APPROACHING = "APPROACHING"
DIR_AWAY = "MOVING_AWAY"
DIR_STATIONARY = "STATIONARY"
DIR_UNKNOWN = "UNKNOWN"

_HISTORY_LEN = 24
_STALE_SECONDS = 3.0
_STATIONARY_PX = 12.0          # dead-zone: ignore tiny jitter
_MIN_DIR_PX = 18.0             # min displacement before L/R/U/D
_APPROACH_RATIO = 1.22         # stronger than before — less false APPROACHING
_AWAY_RATIO = 0.82
_AREA_PERSIST = 3              # consecutive frames area trend must hold


@dataclass
class DetectedEntity:
    track_id: int
    cls: str = ""
    conf: float = 0.0
    bbox: Optional[list] = None
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    history: Deque[Tuple[float, float, float, float]] = field(
        default_factory=lambda: deque(maxlen=_HISTORY_LEN)
    )
    direction: str = DIR_UNKNOWN
    status: str = "STATIONARY"
    speed_px_s: float = 0.0
    zone: str = "CENTER"  # 3x3 label
    _area_trend: int = 0  # +grow, -shrink streak
    _dir_hold: str = DIR_UNKNOWN
    _dir_hold_count: int = 0


def grid_zone_3x3(cx: float, cy: float, frame_w: float, frame_h: float) -> str:
    """Return TOP_LEFT … BOTTOM_RIGHT from center point."""
    if frame_w <= 1 or frame_h <= 1:
        return "CENTER"
    col = 0 if cx < frame_w / 3 else (2 if cx > 2 * frame_w / 3 else 1)
    row = 0 if cy < frame_h / 3 else (2 if cy > 2 * frame_h / 3 else 1)
    names = [
        ["TOP_LEFT", "TOP_CENTER", "TOP_RIGHT"],
        ["CENTER_LEFT", "CENTER", "CENTER_RIGHT"],
        ["BOTTOM_LEFT", "BOTTOM_CENTER", "BOTTOM_RIGHT"],
    ]
    return names[row][col]


class EntityTracker:
    def __init__(self) -> None:
        self._entities: Dict[int, DetectedEntity] = {}
        self._seen_unique: Dict[str, set] = {}  # class -> set of track ids ever
        self._entered: set = set()  # track ids that already fired ENTER

    def update(
        self,
        track_id: int,
        cls: str,
        conf: float,
        bbox: list,
        frame_w: Optional[float] = None,
        frame_h: Optional[float] = None,
    ) -> DetectedEntity:
        now = time.time()
        is_new = track_id not in self._entities
        ent = self._entities.get(track_id)
        if ent is None:
            ent = DetectedEntity(track_id=track_id, cls=cls, conf=conf, bbox=bbox)
            self._entities[track_id] = ent

        ent.cls = cls or ent.cls
        ent.conf = conf
        ent.bbox = bbox
        ent.last_seen = now

        key = (cls or "unknown").lower()
        self._seen_unique.setdefault(key, set()).add(track_id)

        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            area = max(0.0, (x2 - x1) * (y2 - y1))
        except (TypeError, ValueError, IndexError):
            return ent

        ent.history.append((now, cx, cy, area))
        fw = float(frame_w or 0) or 640.0
        fh = float(frame_h or 0) or 480.0
        ent.zone = grid_zone_3x3(cx, cy, fw, fh)
        self._classify_motion(ent)
        return ent

    def _classify_motion(self, ent: DetectedEntity) -> None:
        hist = list(ent.history)
        if len(hist) < 3:
            ent.direction = DIR_UNKNOWN
            ent.status = "STATIONARY"
            ent.speed_px_s = 0.0
            return

        # Rolling window: last ~8 samples vs earlier half for stability
        recent = hist[-8:] if len(hist) >= 8 else hist
        older = hist[: max(1, len(hist) // 2)]
        t0, x0, y0, a0 = older[0]
        t1, x1, y1, a1 = recent[-1]
        # Prefer mean of recent centers
        if len(recent) >= 3:
            x1 = sum(p[1] for p in recent) / len(recent)
            y1 = sum(p[2] for p in recent) / len(recent)
            a1 = sum(p[3] for p in recent) / len(recent)
            t1 = recent[-1][0]
        if len(older) >= 2:
            x0 = sum(p[1] for p in older) / len(older)
            y0 = sum(p[2] for p in older) / len(older)
            a0 = sum(p[3] for p in older) / len(older)
            t0 = older[0][0]

        dt = t1 - t0
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        # Guard against same-timestamp batch updates (tests / stalled clock)
        if dt < 1e-3:
            ent.speed_px_s = 0.0
            ent.direction = DIR_STATIONARY
            ent.status = "STATIONARY"
            return
        speed = dist / dt
        ent.speed_px_s = round(min(speed, 5000.0), 1)  # clamp absurd values

        area_ratio = (a1 / a0) if a0 > 1e-6 else 1.0
        if area_ratio >= _APPROACH_RATIO:
            ent._area_trend = max(0, ent._area_trend) + 1
        elif area_ratio <= _AWAY_RATIO:
            ent._area_trend = min(0, ent._area_trend) - 1
        else:
            ent._area_trend = 0

        if dist < _STATIONARY_PX and abs(ent._area_trend) < _AREA_PERSIST:
            candidate = DIR_STATIONARY
            ent.status = "STATIONARY"
        else:
            ent.status = "MOVING"
            if ent._area_trend >= _AREA_PERSIST:
                candidate = DIR_APPROACHING
            elif ent._area_trend <= -_AREA_PERSIST:
                candidate = DIR_AWAY
            elif dist >= _MIN_DIR_PX and abs(dx) >= abs(dy):
                candidate = DIR_RIGHT if dx > 0 else DIR_LEFT
            elif dist >= _MIN_DIR_PX:
                candidate = DIR_DOWN if dy > 0 else DIR_UP
            else:
                candidate = DIR_STATIONARY
                ent.status = "STATIONARY"

        # Direction persistence: require 2 consistent votes to switch
        if candidate == ent._dir_hold:
            ent._dir_hold_count += 1
        else:
            if ent._dir_hold_count <= 1 and candidate != DIR_STATIONARY:
                ent._dir_hold = candidate
                ent._dir_hold_count = 1
            else:
                ent._dir_hold = candidate
                ent._dir_hold_count = 1
        if ent._dir_hold_count >= 2 or candidate == DIR_STATIONARY:
            ent.direction = candidate
        # else keep previous ent.direction

    def pop_enter_exit_events(self) -> List[dict]:
        """Return enter/left events since last call; debounce per track."""
        events = []
        now = time.time()
        live = set(self._entities.keys())
        for tid, ent in list(self._entities.items()):
            if tid not in self._entered:
                self._entered.add(tid)
                events.append({
                    "event_type": "OBJECT_ENTERED",
                    "person_id": tid,
                    "class": ent.cls,
                    "score": round(ent.conf, 3),
                    "edge": ent.zone,
                })
        stale = [tid for tid, e in self._entities.items() if now - e.last_seen > _STALE_SECONDS]
        for tid in stale:
            ent = self._entities.pop(tid)
            events.append({
                "event_type": "OBJECT_LEFT",
                "person_id": tid,
                "class": ent.cls,
                "score": round(ent.conf, 3),
                "edge": ent.zone,
            })
            self._entered.discard(tid)
        return events

    def remove_stale(self) -> None:
        now = time.time()
        stale = [tid for tid, e in self._entities.items() if now - e.last_seen > _STALE_SECONDS]
        for tid in stale:
            self._entities.pop(tid, None)
            self._entered.discard(tid)

    def all_entities(self) -> List[DetectedEntity]:
        return list(self._entities.values())

    def unique_counts(self) -> Dict[str, int]:
        return {k: len(v) for k, v in self._seen_unique.items()}

    def clear(self) -> None:
        self._entities.clear()
        self._seen_unique.clear()
        self._entered.clear()


def speed_label(speed_px_s: float) -> str:
    """Relative image-space speed only (not real-world m/s)."""
    try:
        v = float(speed_px_s)
    except (TypeError, ValueError):
        return "Unknown"
    if v < 5:
        return "Stationary · 0 px/s"
    if v < 40:
        return f"Slow · {v:.0f} px/s"
    if v < 120:
        return f"Moderate · {v:.0f} px/s"
    return f"Fast · {v:.0f} px/s"


def direction_arrow(direction: str) -> str:
    return {
        DIR_LEFT: "\u2190",
        DIR_RIGHT: "\u2192",
        DIR_UP: "\u2191",
        DIR_DOWN: "\u2193",
        DIR_APPROACHING: "\u25ce",
        DIR_AWAY: "\u25cb",
        DIR_STATIONARY: "\u25a0",
    }.get(direction, "?")


def format_zone_label(zone: str) -> str:
    return (zone or "CENTER").replace("_", " ").title()
