"""
utils/alerts.py — Alert triggering, evidence screenshot capture, and beep.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from config import ALERT_BEEP, ALERT_BEEP_DURATION, ALERT_BEEP_FREQ, EVIDENCE_DIR
from utils.tracking import PersonRecord
from utils.behavior import explain_alert


class AlertManager:
    """
    Handles alert triggering, screenshot capture, and duplicate prevention.
    """

    def __init__(self) -> None:
        os.makedirs(EVIDENCE_DIR, exist_ok=True)
        self._active_alert_ids: set = set()   # IDs currently in ALERTED state

    def trigger_alert(
        self,
        person: PersonRecord,
        frame: np.ndarray,
        logger=None,
    ) -> Optional[str]:
        """
        Trigger an alert for `person`:
        1. Save an evidence screenshot.
        2. Play beep (Windows only).
        3. Log to CSV via `logger`.
        4. Update person's alert tracking.

        Returns the screenshot filename, or None if the alert was suppressed.
        """
        now = time.time()

        # Cooldown guard (already enforced in behavior.py, double-check here)
        if now - person.last_alert_time < 1.0:
            return None

        # Save screenshot
        reasons = explain_alert(person)
        screenshot_path = self._save_screenshot(frame, person.track_id, reasons)

        # Play beep on Windows
        if ALERT_BEEP:
            try:
                import winsound
                winsound.Beep(ALERT_BEEP_FREQ, ALERT_BEEP_DURATION)
            except (ImportError, RuntimeError, OSError, Exception):
                pass  # Non-Windows, audio unavailable, or any audio error — silently skip

        # Update person record
        person.last_alert_time = now
        person.total_alerts += 1
        self._active_alert_ids.add(person.track_id)

        # CSV log
        if logger is not None:
            logger.log_alert(person.track_id, person.suspicion_score, screenshot_path)

        print(
            f"[ALERT] ⚠  POTENTIALLY SUSPICIOUS ACTIVITY — HUMAN VERIFICATION REQUIRED\n"
            f"         Person ID {person.track_id:02d} | "
            f"Score: {person.suspicion_score:.2f} | "
            f"Screenshot: {screenshot_path}\n"
            f"         Reasons: {'; '.join(reasons)}"
        )
        return screenshot_path

    def clear_alert(self, track_id: int) -> None:
        """Remove a person from the active-alert set (they've recovered)."""
        self._active_alert_ids.discard(track_id)

    def _save_screenshot(self, frame: np.ndarray, track_id: int, reasons: Optional[list] = None) -> str:
        """
        Save an annotated screenshot to the evidence folder.
        Returns the relative file path.
        """
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"alert_{ts}_ID-{track_id:02d}.jpg"
        filepath = os.path.join(EVIDENCE_DIR, filename)

        # Add a prominent alert banner to the saved image, plus the
        # explainable reasons the score was elevated (section 45 —
        # "no single alert without a WHY").
        annotated = frame.copy()
        banner_h = 60
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], banner_h), (0, 0, 180), -1)
        cv2.putText(
            annotated,
            f"POTENTIALLY SUSPICIOUS ACTIVITY - HUMAN VERIFICATION REQUIRED - ID {track_id:02d}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if reasons:
            reason_h = 24 * len(reasons) + 12
            cv2.rectangle(
                annotated, (0, banner_h), (annotated.shape[1], banner_h + reason_h), (20, 20, 20), -1
            )
            for i, r in enumerate(reasons):
                cv2.putText(
                    annotated, f"- {r}", (10, banner_h + 22 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                )

        try:
            cv2.imwrite(filepath, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        except Exception as e:
            print(f"[ALERT] Warning: Could not save screenshot — {e}")
            return ""

        return filepath
