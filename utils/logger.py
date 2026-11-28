"""
utils/logger.py — CSV event logging for the suspicious activity detection system.

Automatically creates the CSV file with headers if it does not exist.
Handles restarts without corrupting existing data.
"""

from __future__ import annotations

import csv
import os
import time
from datetime import datetime
from typing import Optional

from config import CSV_PATH, LOGS_DIR

# CSV column headers
CSV_COLUMNS = [
    "timestamp",
    "person_id",
    "event_type",
    "score",
    "status",
    "screenshot",
]

# Valid event type constants (import these from logger to ensure consistency)
EVENT_ENTERED_SHELF = "PERSON_ENTERED_SHELF_ZONE"
EVENT_HAND_NEAR = "HAND_NEAR_SHELF"
EVENT_SUSTAINED = "SUSTAINED_INTERACTION"
EVENT_OBJECT = "OBJECT_INTERACTION"
EVENT_SUSPICIOUS = "SUSPICIOUS_ACTIVITY"
EVENT_ALERT = "ALERT_TRIGGERED"


class CSVLogger:
    """
    Thread-safe-ish (single-process) CSV event logger.

    Usage:
        logger = CSVLogger()
        logger.log(person_id=3, event_type=EVENT_ALERT, score=0.85,
                   status="ALERTED", screenshot="evidence/alert_2024-01-01_ID-03.jpg")
    """

    def __init__(self, csv_path: str = CSV_PATH) -> None:
        self.csv_path = csv_path
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create the logs directory and CSV header row if needed."""
        os.makedirs(LOGS_DIR, exist_ok=True)
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()

    def log(
        self,
        person_id: int,
        event_type: str,
        score: float,
        status: str,
        screenshot: Optional[str] = "",
    ) -> None:
        """Append a single event row to the CSV."""
        row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "person_id": person_id,
            "event_type": event_type,
            "score": f"{score:.4f}",
            "status": status,
            "screenshot": screenshot or "",
        }
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writerow(row)
        except OSError as e:
            print(f"[LOGGER] Warning: Could not write to CSV — {e}")

    def log_entered_shelf(self, person_id: int, score: float) -> None:
        self.log(person_id, EVENT_ENTERED_SHELF, score, "NEAR_SHELF")

    def log_hand_near(self, person_id: int, score: float) -> None:
        self.log(person_id, EVENT_HAND_NEAR, score, "HAND_NEAR_SHELF")

    def log_sustained(self, person_id: int, score: float) -> None:
        self.log(person_id, EVENT_SUSTAINED, score, "SUSTAINED_INTERACTION")

    def log_object_interaction(self, person_id: int, score: float) -> None:
        self.log(person_id, EVENT_OBJECT, score, "OBJECT_INTERACTION")

    def log_suspicious(self, person_id: int, score: float) -> None:
        self.log(person_id, EVENT_SUSPICIOUS, score, "SUSPICIOUS")

    def log_alert(
        self, person_id: int, score: float, screenshot: str = ""
    ) -> None:
        self.log(person_id, EVENT_ALERT, score, "ALERTED", screenshot)
