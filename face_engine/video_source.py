"""
video_source.py — Unified video, webcam, server camera, and stream reader.

Strict separation of frame-delivery semantics:
    - Live sources (server /dev/video* cameras, RTSP/HTTP streams):
      ThreadedCamera uses a 1-slot LifoQueue to drop stale frames and minimize latency.
    - Uploaded video files (.mp4, .avi, .mov, .mkv, .webm):
      SequentialVideoReader uses a bounded FIFO queue over sequential VideoCapture.read()
      so ZERO frames are randomly dropped — preserving ByteTrack Kalman continuity and
      deterministic recognition across runs.
"""

from __future__ import annotations

import glob
import logging
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


class ThreadedCamera:
    """
    Live camera / network stream reader with 1-slot LIFO queue (lowest latency).
    Stale unread frames are replaced immediately by the freshest frame.
    """

    def __init__(self, src: Any = 0) -> None:
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.src = src
        self.is_live = True
        self.cap = cv2.VideoCapture(src)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self._q: queue.LifoQueue = queue.LifoQueue(maxsize=1)
        self._last_grabbed = False
        self._last_frame: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

        grabbed, frame = self.cap.read()
        if grabbed and frame is not None:
            self._q.put_nowait((grabbed, frame))
            self._last_grabbed = True
            self._last_frame = frame

    def start(self) -> "ThreadedCamera":
        if self.thread is not None and self.thread.is_alive():
            return self
        self.thread = threading.Thread(target=self._update_loop, daemon=True)
        self.thread.start()
        return self

    def _update_loop(self) -> None:
        while not self._stop_event.is_set():
            grabbed, frame = self.cap.read()
            if not grabbed or frame is None:
                self._stop_event.set()
                return
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self._q.put_nowait((grabbed, frame))
            time.sleep(0.005)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        try:
            grabbed, frame = self._q.get_nowait()
            self._last_grabbed = grabbed
            self._last_frame = frame
            return grabbed, frame
        except queue.Empty:
            return self._last_grabbed, self._last_frame

    def get(self, prop_id: int) -> float:
        return self.cap.get(prop_id)

    def isOpened(self) -> bool:
        if not self.cap.isOpened() or self._stop_event.is_set():
            return False
        if self.thread is not None and not self.thread.is_alive():
            return False
        return True

    def release(self) -> None:
        self._stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()


class SequentialVideoReader:
    """
    Deterministic bounded-FIFO reader for uploaded video files.
    Never drops frames: every frame from 0..N-1 is delivered in exact order.
    """

    def __init__(self, path: str, max_buffer: int = 16) -> None:
        self.src = path
        self.is_live = False
        self.cap = cv2.VideoCapture(str(path))
        self._q: queue.Queue = queue.Queue(maxsize=max_buffer)
        self._stop_event = threading.Event()
        self._eof = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        if self.cap.isOpened():
            self._thread.start()
        else:
            self._eof.set()

    def _read_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    break
                while not self._stop_event.is_set():
                    try:
                        self._q.put((True, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            self._eof.set()
            try:
                self._q.put((False, None), timeout=0.1)
            except queue.Full:
                pass

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._stop_event.is_set():
            return False, None
        while True:
            try:
                return self._q.get(timeout=0.2)
            except queue.Empty:
                if self._eof.is_set():
                    return False, None

    def get(self, prop_id: int) -> float:
        return self.cap.get(prop_id)

    def isOpened(self) -> bool:
        return self.cap.isOpened() and not (self._eof.is_set() and self._q.empty())

    def release(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.cap.release()


def open_video_source(input_source: Any):
    """
    Open any supported video source:
      - Already-open camera object -> lightweight non-closing wrapper
      - Integer / digit string / rtsp / http -> ThreadedCamera (live LIFO)
      - Video file path -> SequentialVideoReader (deterministic FIFO, zero frame drops)
    """
    if hasattr(input_source, "read") and hasattr(input_source, "isOpened"):
        class _SharedCameraWrapper:
            def __init__(self, cam) -> None:
                self._cam = cam
                self.is_live = getattr(cam, "is_live", True)

            def read(self):
                return self._cam.read()

            def isOpened(self) -> bool:
                return self._cam.isOpened()

            def get(self, prop_id: int) -> float:
                return self._cam.get(prop_id)

            def release(self) -> None:
                pass

        return _SharedCameraWrapper(input_source)

    if isinstance(input_source, str) and input_source.isdigit():
        input_source = int(input_source)

    if isinstance(input_source, int) or str(input_source).startswith(("rtsp://", "http://", "https://")):
        return ThreadedCamera(input_source).start()

    return SequentialVideoReader(str(input_source))


def discover_server_cameras(max_indices: int = 6) -> List[Dict[str, Any]]:
    """
    Discover camera devices attached to the server (e.g. /dev/video0, USB webcams).
    Only includes devices that actually open and yield a valid frame.
    """
    candidates: List[int] = []
    dev_nodes = sorted(glob.glob("/dev/video*"))
    for node in dev_nodes:
        suffix = node.replace("/dev/video", "")
        if suffix.isdigit():
            candidates.append(int(suffix))

    if not candidates:
        candidates = list(range(max_indices))

    found: List[Dict[str, Any]] = []
    for idx in candidates[:max_indices]:
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or (frame.shape[1] if ok and frame is not None else 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or (frame.shape[0] if ok and frame is not None else 0)
        cap.release()
        if ok and frame is not None and w > 0 and h > 0:
            found.append(
                {
                    "index": idx,
                    "device": f"/dev/video{idx}",
                    "name": f"Server Camera {idx}",
                    "width": w,
                    "height": h,
                }
            )
    return found
