"""
utils/extensions.py — Optional feature extensions.

All features here are OFF by default and activate only when the matching
environment variable / config path is set. They do not change the core
detection loop when disabled.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

_log = logging.getLogger("aivision.extensions")

# ---------------------------------------------------------------------------
# Role-based passwords — single source of truth (use secrets.compare_digest)
# ---------------------------------------------------------------------------
# AIVISION_PASSWORD          → operator
# AIVISION_MANAGER_PASSWORD  → manager (config, reports, sensitive ops)
# If manager password is unset, only the operator password is accepted.


def resolve_role(submitted: str, operator_password: str = "") -> Optional[str]:
    """Return 'manager' | 'operator' | None for a submitted password.

    Uses constant-time comparison. Pass the effective operator password
    (env or generated) so generated one-time passwords work correctly.
    """
    if not submitted:
        return None
    op = operator_password or os.environ.get("AIVISION_PASSWORD", "") or ""
    mg = os.environ.get("AIVISION_MANAGER_PASSWORD", "") or ""
    if mg and secrets.compare_digest(submitted, mg):
        return "manager"
    if op and secrets.compare_digest(submitted, op):
        return "operator"
    return None


# ---------------------------------------------------------------------------
# Telegram push alerts
# ---------------------------------------------------------------------------
_TELEGRAM_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
_TELEGRAM_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
_TELEGRAM_ENABLED = bool(_TELEGRAM_TOKEN and _TELEGRAM_CHAT)
_telegram_last: Dict[int, float] = {}
_TELEGRAM_COOLDOWN = float(os.environ.get("TELEGRAM_COOLDOWN_SEC", "60"))


def telegram_enabled() -> bool:
    return _TELEGRAM_ENABLED


def _telegram_post(text: str) -> None:
    """Internal: POST a plain text message to Telegram (fire-and-forget)."""
    if not _TELEGRAM_ENABLED:
        return

    def _post() -> None:
        url = f"https://api.telegram.org/bot{_TELEGRAM_TOKEN}/sendMessage"
        payload = json.dumps({
            "chat_id": _TELEGRAM_CHAT,
            "text": text,
            "disable_web_page_preview": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            _log.warning("Telegram send failed: %s", e)

    threading.Thread(target=_post, daemon=True).start()


def send_telegram_message(text: str) -> None:
    """Send a free-form Telegram message (e.g. harmful-object alerts)."""
    if not text:
        return
    _telegram_post(text)


def send_telegram_alert(person_id: int, score: float, components: Optional[dict] = None) -> None:
    """Fire-and-forget Telegram message for a person suspicion alert."""
    if not _TELEGRAM_ENABLED:
        return
    now = time.time()
    last = _telegram_last.get(person_id, 0.0)
    if now - last < _TELEGRAM_COOLDOWN:
        return
    _telegram_last[person_id] = now

    lines = [
        "⚠ AI Vision Alert",
        f"Person #{person_id:02d}",
        f"Suspicion Index: {score:.2f}",
        "Requires HUMAN verification.",
    ]
    if components:
        top = sorted(components.items(), key=lambda kv: -kv[1])[:4]
        for k, v in top:
            lines.append(f"  · {k}: +{v:.2f}")
    _telegram_post("\n".join(lines))


# ---------------------------------------------------------------------------
# Interaction heatmap (zone heat)
# ---------------------------------------------------------------------------
# Stores recent interaction centers (normalized 0-1) for analytics.
_HEAT_LOCK = threading.Lock()
_HEAT_POINTS: Deque[Tuple[float, float, float]] = deque(maxlen=2000)  # x, y, ts


def record_interaction_point(cx: float, cy: float, frame_w: float, frame_h: float) -> None:
    if frame_w <= 1 or frame_h <= 1:
        return
    nx = max(0.0, min(1.0, cx / frame_w))
    ny = max(0.0, min(1.0, cy / frame_h))
    with _HEAT_LOCK:
        _HEAT_POINTS.append((nx, ny, time.time()))


def heatmap_grid(bins: int = 12, max_age_sec: float = 3600.0) -> Dict:
    """Return a bins×bins intensity grid (row-major) for recent points."""
    now = time.time()
    grid = [[0 for _ in range(bins)] for _ in range(bins)]
    with _HEAT_LOCK:
        pts = list(_HEAT_POINTS)
    for nx, ny, ts in pts:
        if now - ts > max_age_sec:
            continue
        ix = min(bins - 1, int(nx * bins))
        iy = min(bins - 1, int(ny * bins))
        grid[iy][ix] += 1
    peak = max((max(row) for row in grid), default=0)
    return {"bins": bins, "peak": peak, "grid": grid, "points": len(pts)}


def clear_heatmap() -> None:
    with _HEAT_LOCK:
        _HEAT_POINTS.clear()


# ---------------------------------------------------------------------------
# False-positive learning (lightweight threshold nudge)
# ---------------------------------------------------------------------------
# When operators mark many alerts as false_positive, slightly raise the
# effective suspicion threshold (capped). Confirmed alerts nudge it back down.
# State is session-only unless persisted by the caller.

class FPLearner:
    def __init__(self, base_threshold: float = 0.55) -> None:
        self.base = base_threshold
        self.fp_count = 0
        self.confirmed_count = 0
        self._lock = threading.Lock()

    def record(self, label: str) -> None:
        with self._lock:
            if label in ("false_positive", "fp"):
                self.fp_count += 1
            elif label in ("confirmed", "true_positive", "tp"):
                self.confirmed_count += 1

    def effective_threshold(self, configured: float = None) -> float:
        base = self.base if configured is None else float(configured)
        with self._lock:
            delta = min(0.15, self.fp_count * 0.01) - min(0.08, self.confirmed_count * 0.005)
            return max(0.35, min(0.85, base + delta))

    def stats(self) -> dict:
        with self._lock:
            return {
                "false_positives": self.fp_count,
                "confirmed": self.confirmed_count,
                "fp_count": self.fp_count,
                "confirmed_count": self.confirmed_count,
            }

    def reset(self) -> None:
        with self._lock:
            self.fp_count = 0
            self.confirmed_count = 0


fp_learner = FPLearner()


# ---------------------------------------------------------------------------
# Camera source parsing
# ---------------------------------------------------------------------------
def parse_camera_sources(raw: Optional[str] = None) -> List[Dict[str, str]]:
    """Parse CAMERA_SOURCES env: 'id|label;id|label' into list of dicts."""
    sources: List[Dict[str, str]] = []
    text = (raw or os.environ.get("CAMERA_SOURCES", "") or "").strip()
    if not text:
        return [{"id": "0", "label": "Webcam 0"}]
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if "|" in part:
            sid, label = part.split("|", 1)
            sources.append({"id": sid.strip(), "label": label.strip() or sid.strip()})
        else:
            sources.append({"id": part, "label": part})
    return sources or [{"id": "0", "label": "Webcam 0"}]
