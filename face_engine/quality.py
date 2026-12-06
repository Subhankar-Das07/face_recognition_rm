"""
quality.py — Face Image Quality Assessment (FIQA): Neural eDifFIQA(T) + Embedding Norm + Pose/Blur.

Returns structured per-face telemetry:
    {pose_ok, laplacian_var, embedding_norm, fiqa_score, combined_quality}
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from face_engine.config import ENABLE_NEURAL_FIQA, MODELS_CACHE_DIR
from face_engine.ort_utils import create_ort_session

log = logging.getLogger(__name__)


@dataclass
class QualityTelemetry:
    pose_ok: bool
    laplacian_var: float
    embedding_norm: float
    fiqa_score: Optional[float]
    combined_quality: float
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "pose_ok": self.pose_ok,
            "laplacian_var": round(float(self.laplacian_var), 2),
            "embedding_norm": round(float(self.embedding_norm), 3),
            "fiqa_score": round(float(self.fiqa_score), 4) if self.fiqa_score is not None else None,
            "combined_quality": round(float(self.combined_quality), 4),
        }


class FaceQualityAssessor:
    """
    Combines classical pose/blur heuristics, embedding L2-norm magnitude,
    and optional eDifFIQA(T) ONNX neural face quality prediction.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        enabled: bool = ENABLE_NEURAL_FIQA,
    ) -> None:
        self.model_path = model_path or os.path.join(MODELS_CACHE_DIR, "fiqa", "ediffiqa_t.onnx")
        self.enabled = bool(enabled)
        self._session = None
        self._input_name: Optional[str] = None
        self._output_names = []
        self._loaded = False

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
            return False
        try:
            sess, provider = create_ort_session(self.model_path)
            self._session = sess
            self._input_name = sess.get_inputs()[0].name
            self._output_names = [o.name for o in sess.get_outputs()]
            self._loaded = True
            log.info("[FIQA] Loaded eDifFIQA-T (%s).", provider)
            return True
        except Exception as exc:
            log.warning("[FIQA] Failed loading %s: %s", self.model_path, exc)
            return False

    def warmup(self) -> bool:
        if not self._load():
            return False
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self._session.run(self._output_names, {self._input_name: dummy})
        return True

    def score_fiqa(self, aligned_112_bgr: Optional[np.ndarray]) -> Tuple[Optional[float], float]:
        """Run eDifFIQA(T) on a 112x112 aligned BGR face crop (converted to RGB [-1, 1])."""
        if aligned_112_bgr is None or aligned_112_bgr.size == 0:
            return None, 0.0
        if not self._load():
            return None, 0.0

        t0 = time.perf_counter()
        img = aligned_112_bgr
        if img.shape[0] != 112 or img.shape[1] != 112:
            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb / 255.0 - 0.5) / 0.5
        tensor = normed.transpose(2, 0, 1)[None, :, :, :]
        raw = self._session.run(self._output_names, {self._input_name: tensor})[0]
        score = float(np.clip(np.squeeze(raw), 0.0, 1.0))
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return round(score, 4), ms

    def assess(
        self,
        pose_ok: bool,
        laplacian_var: float,
        heuristic_quality: float,
        aligned_crop: Optional[np.ndarray] = None,
        embedding_norm: float = 0.0,
    ) -> QualityTelemetry:
        fiqa_score, ms = self.score_fiqa(aligned_crop)

        # Normalize embedding L2 magnitude: ArcFace raw norms typically sit in [10, 28].
        # If model outputs already-normalized unit vectors (e.g. AdaFace ONNX graph = 1.0),
        # avoid penalizing by treating norm_signal neutrally.
        if embedding_norm > 1.5:
            norm_signal = float(np.clip((embedding_norm - 8.0) / 18.0, 0.0, 1.0))
        else:
            norm_signal = heuristic_quality

        if fiqa_score is not None:
            combined = (
                0.55 * fiqa_score
                + 0.25 * heuristic_quality
                + 0.10 * norm_signal
                + 0.10 * (1.0 if pose_ok else 0.2)
            )
        else:
            combined = 0.70 * heuristic_quality + 0.20 * norm_signal + 0.10 * (1.0 if pose_ok else 0.2)

        return QualityTelemetry(
            pose_ok=bool(pose_ok),
            laplacian_var=float(laplacian_var),
            embedding_norm=float(embedding_norm),
            fiqa_score=fiqa_score,
            combined_quality=round(float(np.clip(combined, 0.0, 1.0)), 4),
            latency_ms=ms,
        )
