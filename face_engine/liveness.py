"""
liveness.py — Pure ONNX Runtime Face Anti-Spoofing (MiniFASNetV2).

Implements Silent-Face-Anti-Spoofing inference:
    - Crops a 2.7x context box centered on the detected face bbox (80x80 BGR float32 [0..255]).
    - Dynamically inspects ONNX input/output tensor shapes (handles 3-class [print, live, replay]
      or 2-class [spoof, live] output layouts).
    - Degrades gracefully if MiniFASNetV2.onnx is not present on disk.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from face_engine.config import ENABLE_LIVENESS, LIVENESS_THRESHOLD, MODELS_CACHE_DIR
from face_engine.ort_utils import create_ort_session

log = logging.getLogger(__name__)


@dataclass
class LivenessResult:
    enabled: bool
    is_live: bool
    live_score: float
    spoof_print_score: float
    spoof_replay_score: float
    status: str            # "LIVE" | "SPOOF" | "BYPASSED"
    latency_ms: float = 0.0


def crop_for_liveness(
    frame: np.ndarray,
    bbox: np.ndarray,
    scale: float = 2.7,
    out_w: int = 80,
    out_h: int = 80,
) -> np.ndarray:
    """
    Compute the Silent-Face-Anti-Spoofing 2.7x scaled context crop around `bbox`,
    clamped safely to image boundaries and resized to (out_w, out_h).
    """
    src_h, src_w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    eff_scale = min((src_h - 1.0) / bh, min((src_w - 1.0) / bw, scale))
    eff_scale = max(1.0, eff_scale)

    new_w = bw * eff_scale
    new_h = bh * eff_scale
    cx = x1 + bw * 0.5
    cy = y1 + bh * 0.5

    left = max(0, int(round(cx - new_w * 0.5)))
    top = max(0, int(round(cy - new_h * 0.5)))
    right = min(src_w, int(round(cx + new_w * 0.5)))
    bottom = min(src_h, int(round(cy + new_h * 0.5)))

    if right <= left or bottom <= top:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    patch = frame[top:bottom, left:right]
    return cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_LINEAR)


class FaceLivenessDetector:
    """Thread-safe MiniFASNetV2 ONNX anti-spoofing classifier."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        threshold: float = LIVENESS_THRESHOLD,
        enabled: bool = ENABLE_LIVENESS,
    ) -> None:
        self.model_path = model_path or os.path.join(MODELS_CACHE_DIR, "liveness", "MiniFASNetV2.onnx")
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        self._session = None
        self._input_name: Optional[str] = None
        self._output_names = []
        self._in_hw: Tuple[int, int] = (80, 80)
        self._num_classes: int = 3
        self._loaded = False
        self._available = os.path.exists(self.model_path)
        self._provider = "CPUExecutionProvider"

    @property
    def is_available(self) -> bool:
        return os.path.exists(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def _load(self) -> bool:
        if self._loaded:
            return True
        if not self.enabled or not os.path.exists(self.model_path):
            self._available = False
            return False
        try:
            sess, provider = create_ort_session(self.model_path)
            inp = sess.get_inputs()[0]
            out = sess.get_outputs()[0]
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                self._in_hw = (int(inp.shape[2]), int(inp.shape[3]))
            if len(out.shape) >= 2 and isinstance(out.shape[-1], int):
                self._num_classes = int(out.shape[-1])

            self._session = sess
            self._input_name = inp.name
            self._output_names = [o.name for o in sess.get_outputs()]
            self._provider = provider
            self._loaded = True
            self._available = True
            log.info(
                "[Liveness] Loaded MiniFASNetV2 (%dx%d, classes=%d, provider=%s).",
                self._in_hw[0],
                self._in_hw[1],
                self._num_classes,
                self._provider,
            )
            return True
        except Exception as exc:
            log.warning("[Liveness] Failed loading %s: %s", self.model_path, exc)
            self._available = False
            return False

    def warmup(self) -> bool:
        if not self._load():
            return False
        h, w = self._in_hw
        dummy = np.zeros((1, 3, h, w), dtype=np.float32)
        self._session.run(self._output_names, {self._input_name: dummy})
        return True

    def check(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        threshold: Optional[float] = None,
        enabled: Optional[bool] = None,
    ) -> LivenessResult:
        use_enabled = self.enabled if enabled is None else bool(enabled)
        thresh = self.threshold if threshold is None else float(threshold)
        if not use_enabled or not self._load():
            return LivenessResult(
                enabled=False,
                is_live=True,
                live_score=1.0,
                spoof_print_score=0.0,
                spoof_replay_score=0.0,
                status="BYPASSED",
            )

        t0 = time.perf_counter()
        in_h, in_w = self._in_hw
        crop = crop_for_liveness(frame, bbox, scale=2.7, out_w=in_w, out_h=in_h)
        # Silent-Face-Anti-Spoofing expects BGR float32 [0..255], NCHW
        tensor = crop.astype(np.float32).transpose(2, 0, 1)[None, :, :, :]
        logits = self._session.run(self._output_names, {self._input_name: tensor})[0][0]
        probs = _softmax(logits)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if probs.size >= 3:
            # Minivision 3-class convention: 0=print/bg, 1=live, 2=replay
            print_p = float(probs[0])
            live_p = float(probs[1])
            replay_p = float(probs[2])
        elif probs.size == 2:
            print_p = float(probs[0])
            live_p = float(probs[1])
            replay_p = 0.0
        else:
            live_p = float(probs[0])
            print_p = 1.0 - live_p
            replay_p = 0.0

        is_live = live_p >= thresh
        return LivenessResult(
            enabled=True,
            is_live=is_live,
            live_score=round(live_p, 4),
            spoof_print_score=round(print_p, 4),
            spoof_replay_score=round(replay_p, 4),
            status="LIVE" if is_live else "SPOOF",
            latency_ms=latency_ms,
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32).reshape(-1)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / np.sum(ex)
