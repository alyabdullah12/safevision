"""
utils/camera.py — Threaded latest-frame capture for low-latency live video.

The capture thread continuously overwrites a single slot with the newest
frame so the inference loop never processes a stale buffered frame and the
UI never freezes when YOLO is slow (CPU).
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class LatestFrameCapture:
    """
    Background reader that always exposes the most recent frame.

    Usage:
        cam = LatestFrameCapture(0, width=960, height=540)
        if not cam.open():
            ...
        cam.start()
        ok, frame = cam.read()
        cam.stop()
    """

    def __init__(
        self,
        source: Union[int, str],
        width: int = 960,
        height: int = 540,
        use_mjpg: bool = False,
        capture_factory=None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.use_mjpg = use_mjpg
        self._capture_factory = capture_factory
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._opened = False
        self._connected = False
        self._last_ok = 0.0
        self._fail_count = 0
        self.dropped_frames = 0
        self.reconnect_count = 0
        self._frame_seq = 0
        self._last_read_seq = 0

    def open(self) -> bool:
        src = self.source
        if self._capture_factory is not None:
            cap = self._capture_factory(src)
        else:
            is_index = isinstance(src, int) or (isinstance(src, str) and str(src).strip().lstrip("-").isdigit())
            if is_index:
                idx = int(src)
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(str(src).strip())

        if cap is None or not cap.isOpened():
            self._cap = None
            self._opened = False
            self._connected = False
            return False

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))
            # Do NOT force MJPG — some webcams switch to IR/night-style mono stream.
            # Prefer default color format from the driver.
            try:
                # Ask for color if the backend supports it (ignore failures)
                cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
            except Exception:
                pass
        except Exception:
            pass

        self._cap = cap
        self._opened = True
        self._connected = True
        return True

    def start(self) -> None:
        if not self._opened or self._cap is None:
            return
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="LatestFrameCapture", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        is_file = isinstance(self.source, str) and not self.source.lower().startswith(("rtsp://", "http://", "https://"))
        fps = 25.0
        if is_file and self._cap is not None:
            try:
                v_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if v_fps > 0:
                    fps = min(60.0, max(10.0, v_fps))
            except Exception:
                fps = 25.0
        frame_delay = 1.0 / fps

        while self._running:
            if self._cap is None:
                time.sleep(0.05)
                self._try_reopen()
                continue
            t0 = time.time()
            try:
                ret, frame = self._cap.read()
            except Exception:
                ret, frame = False, None
            if not ret or frame is None:
                if is_file and self._cap is not None:
                    # Loop video file seamlessly so surveillance monitoring continues
                    try:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass
                    time.sleep(0.05)
                    continue
                self._fail_count += 1
                self.dropped_frames += 1
                if self._fail_count >= 5:
                    with self._lock:
                        self._connected = False
                        self._frame = None
                time.sleep(0.01)
                # Soft reconnect after sustained failure (USB blip / RTSP drop)
                if self._fail_count >= 30:
                    self._try_reopen()
                    self._fail_count = 0
                continue
            self._fail_count = 0
            self._last_ok = time.time()
            with self._lock:
                if not self._connected and self._frame_seq > 0:
                    self.reconnect_count += 1
                if self._frame is not None and self._last_read_seq < self._frame_seq:
                    self.dropped_frames += 1
                self._frame_seq += 1
                self._frame = frame
                self._connected = True

            if is_file:
                elapsed = time.time() - t0
                rem = frame_delay - elapsed
                if rem > 0:
                    time.sleep(rem)

    def _try_reopen(self) -> None:
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception:
            pass
        self._cap = None
        with self._lock:
            self._connected = False
            self._frame = None
        if self.open():
            self.reconnect_count += 1

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if not self._connected or self._frame is None:
                return False, None
            self._last_read_seq = self._frame_seq
            return True, self._frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None
        self._opened = False
        with self._lock:
            self._connected = False
            self._frame = None

    @property
    def is_opened(self) -> bool:
        return self._opened and self._cap is not None

    @property
    def is_connected(self) -> bool:
        return self._opened and self._connected and self._cap is not None
