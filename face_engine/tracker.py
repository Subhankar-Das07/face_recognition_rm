"""
tracker.py — Two-Stage Kalman + Hungarian ByteTrack face tracker.

Implements the ByteTrack multi-object tracking algorithm:
    1. Constant-velocity 8-D Kalman Filter state [cx, cy, aspect, h, vx, vy, va, vh]
       predicts bounding boxes across frames for smooth occlusion/motion continuity.
    2. Stage 1 association: high-confidence detections (>= activation_thresh) matched
       to active + lost tracks via IoU + Hungarian algorithm (linear_sum_assignment).
    3. Stage 2 association: low-confidence detections matched to remaining active tracks
       so partially blurred/angled faces retain their track ID without spawning duplicates.
    4. Per-track candidate embedding buffers & identified-track bookkeeping so ArcFace
       and Liveness run only when needed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from face_engine.config import (
    BYTETRACK_ACTIVATION_THRESHOLD,
    BYTETRACK_LOST_BUFFER,
    BYTETRACK_MATCHING_THRESHOLD,
    CANDIDATE_MIN_EMBEDDINGS,
)
from face_engine.embedder import FaceResult

log = logging.getLogger(__name__)


@dataclass
class TrackedFace:
    """Detected face enriched with a persistent ByteTrack integer track ID."""

    track_id: int
    bbox: np.ndarray
    raw_bbox: np.ndarray
    score: float
    crop: np.ndarray
    is_quality: bool
    is_frontal: bool = False
    quality_score: float = 0.0
    sharpness: float = 0.0
    kps: Optional[np.ndarray] = None
    aligned_crop: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    embedding_norm: float = 0.0


class _KalmanBoxTrack:
    """Single tracked face bounding box with an 8-D constant-velocity Kalman filter."""

    def __init__(self, track_id: int, bbox: np.ndarray, score: float) -> None:
        self.track_id = track_id
        self.score = float(score)
        self.lost_frames = 0
        self.hits = 1

        # State: [cx, cy, aspect_ratio, height, vx, vy, va, vh]
        self.x = np.zeros((8,), dtype=np.float32)
        self.x[:4] = _xyxy_to_xyah(bbox)
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0]).astype(np.float32)

        self._F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float32)
        self._Q = np.diag([1.0, 1.0, 0.01, 1.0, 0.25, 0.25, 0.005, 0.25]).astype(np.float32)
        self._R = np.diag([1.0, 1.0, 0.05, 1.0]).astype(np.float32)

    def predict(self) -> np.ndarray:
        self.x = self._F @ self.x
        self.x[2] = max(0.2, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = self._F @ self.P @ self._F.T + self._Q
        return self.tlbr()

    def update(self, bbox: np.ndarray, score: float) -> None:
        z = _xyxy_to_xyah(bbox)
        y = z - (self._H @ self.x)
        S = self._H @ self.P @ self._H.T + self._R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        self.x[2] = max(0.2, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        I = np.eye(8, dtype=np.float32)
        self.P = (I - K @ self._H) @ self.P
        self.score = float(score)
        self.lost_frames = 0
        self.hits += 1

    def tlbr(self) -> np.ndarray:
        return _xyah_to_xyxy(self.x[:4])


class FaceTracker:
    """Stateful per-stream ByteTrack tracker with candidate embedding buffers."""

    def __init__(
        self,
        frame_rate: int = 30,
        track_activation_threshold: float = BYTETRACK_ACTIVATION_THRESHOLD,
        lost_track_buffer: int = BYTETRACK_LOST_BUFFER,
        minimum_matching_threshold: float = BYTETRACK_MATCHING_THRESHOLD,
    ) -> None:
        self._frame_rate = max(1, int(frame_rate))
        self._high_thresh = float(track_activation_threshold)
        self._low_thresh = 0.15
        self._lost_buffer = max(1, int(lost_track_buffer))
        # ByteTrack matching threshold (1 - IoU <= thresh => IoU >= 1 - thresh, or min IoU)
        # Support both conventions cleanly: if >= 0.5 treat as max cost (cost <= thresh -> IoU >= 1 - thresh),
        # bounded so IoU >= 0.20 minimum overlap.
        self._min_iou = max(0.20, min(0.50, 1.0 - float(minimum_matching_threshold)))

        self._next_id = 1
        self._tracks: List[_KalmanBoxTrack] = []

        self._candidate_buffers: Dict[int, List[Tuple[np.ndarray, np.ndarray, float]]] = {}
        self._identified_tracks: Dict[int, bool] = {}

    def update(self, face_results: List[FaceResult]) -> List[TrackedFace]:
        """Advance ByteTrack by one frame and return matched TrackedFace objects."""
        # 1. Predict all existing tracks
        for trk in self._tracks:
            trk.predict()

        if not face_results:
            self._age_and_prune(set())
            return []

        det_boxes = np.array([fr.raw_bbox for fr in face_results], dtype=np.float32)
        det_scores = np.array([fr.score for fr in face_results], dtype=np.float32)

        high_inds = [i for i, s in enumerate(det_scores) if s >= self._high_thresh]
        low_inds = [i for i, s in enumerate(det_scores) if self._low_thresh <= s < self._high_thresh]

        active_tracks = [t for t in self._tracks if t.lost_frames == 0]
        lost_tracks = [t for t in self._tracks if t.lost_frames > 0]
        pool_tracks = active_tracks + lost_tracks

        matched_track_ids = set()
        det_to_track: Dict[int, _KalmanBoxTrack] = {}

        # 2. Stage 1: match high-confidence detections to active + lost tracks
        matches_1, unmatched_trks_1, unmatched_dets_1 = _associate_iou(
            pool_tracks, det_boxes, high_inds, min_iou=self._min_iou
        )
        for t_idx, d_idx in matches_1:
            trk = pool_tracks[t_idx]
            trk.update(det_boxes[d_idx], det_scores[d_idx])
            matched_track_ids.add(trk.track_id)
            det_to_track[d_idx] = trk

        # 3. Stage 2: match low-confidence detections to remaining active tracks
        rem_active = [pool_tracks[t_idx] for t_idx in unmatched_trks_1 if pool_tracks[t_idx].lost_frames == 0]
        if rem_active and low_inds:
            matches_2, _, _ = _associate_iou(rem_active, det_boxes, low_inds, min_iou=0.25)
            for t_idx, d_idx in matches_2:
                trk = rem_active[t_idx]
                trk.update(det_boxes[d_idx], det_scores[d_idx])
                matched_track_ids.add(trk.track_id)
                det_to_track[d_idx] = trk

        # 4. Spawn new tracks for unmatched high-confidence detections
        for d_idx in unmatched_dets_1:
            trk = _KalmanBoxTrack(self._next_id, det_boxes[d_idx], det_scores[d_idx])
            self._next_id += 1
            self._tracks.append(trk)
            matched_track_ids.add(trk.track_id)
            det_to_track[d_idx] = trk

        # 5. Age & prune lost tracks
        self._age_and_prune(matched_track_ids)

        # 6. Build TrackedFace outputs
        tracked_faces: List[TrackedFace] = []
        for d_idx, trk in sorted(det_to_track.items()):
            fr = face_results[d_idx]
            tracked_faces.append(
                TrackedFace(
                    track_id=trk.track_id,
                    bbox=fr.bbox,
                    raw_bbox=fr.raw_bbox,
                    score=fr.score,
                    crop=fr.crop,
                    is_quality=fr.is_quality,
                    is_frontal=fr.is_frontal,
                    quality_score=fr.quality_score,
                    sharpness=fr.sharpness,
                    kps=fr.kps,
                    aligned_crop=fr.aligned_crop,
                    embedding=fr.embedding,
                    embedding_norm=fr.embedding_norm,
                )
            )
            if fr.is_quality and fr.embedding is not None:
                self.add_candidate_sample(
                    trk.track_id, fr.embedding, fr.crop, quality_weight=fr.quality_score or 1.0
                )

        return tracked_faces

    def _age_and_prune(self, matched_track_ids: set) -> None:
        kept: List[_KalmanBoxTrack] = []
        for trk in self._tracks:
            if trk.track_id not in matched_track_ids:
                trk.lost_frames += 1
            if trk.lost_frames <= self._lost_buffer:
                kept.append(trk)
            else:
                self.reset_track(trk.track_id)
        self._tracks = kept

    def add_candidate_sample(
        self,
        track_id: int,
        embedding: np.ndarray,
        crop: np.ndarray,
        quality_weight: float = 1.0,
    ) -> None:
        buf = self._candidate_buffers.setdefault(track_id, [])
        if len(buf) < 10:
            buf.append((embedding.copy(), crop.copy(), float(max(0.05, quality_weight))))

    def get_candidate_buffer_len(self, track_id: int) -> int:
        return len(self._candidate_buffers.get(track_id, []))

    def get_candidate_embeddings(
        self, track_id: int, min_samples: int = CANDIDATE_MIN_EMBEDDINGS
    ) -> Optional[Tuple[np.ndarray, List[np.ndarray], np.ndarray]]:
        buf = self._candidate_buffers.get(track_id)
        if not buf or len(buf) < min_samples:
            return None
        embeddings = np.stack([item[0] for item in buf], axis=0)
        crops = [item[1] for item in buf]
        weights = np.array([item[2] for item in buf], dtype=np.float32)
        return embeddings, crops, weights

    def clear_candidate_buffer(self, track_id: int) -> None:
        self._candidate_buffers.pop(track_id, None)

    def mark_identified(self, track_id: int) -> None:
        self._identified_tracks[track_id] = True

    def is_identified(self, track_id: int) -> bool:
        return self._identified_tracks.get(track_id, False)

    def reset_track(self, track_id: int) -> None:
        self._candidate_buffers.pop(track_id, None)
        self._identified_tracks.pop(track_id, None)


def _xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + 0.5 * w
    cy = float(bbox[1]) + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def _xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = [float(v) for v in xyah]
    w = max(1.0, a * h)
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def _associate_iou(
    tracks: List[_KalmanBoxTrack],
    det_boxes: np.ndarray,
    det_indices: List[int],
    min_iou: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if not tracks or not det_indices:
        return [], list(range(len(tracks))), list(det_indices)

    cost = np.ones((len(tracks), len(det_indices)), dtype=np.float32)
    for ti, trk in enumerate(tracks):
        tbox = trk.tlbr()
        for di_pos, di in enumerate(det_indices):
            cost[ti, di_pos] = 1.0 - _iou(tbox, det_boxes[di])

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: List[Tuple[int, int]] = []
    matched_t = set()
    matched_d = set()
    max_cost = 1.0 - min_iou

    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= max_cost:
            matched.append((int(r), det_indices[int(c)]))
            matched_t.add(int(r))
            matched_d.add(det_indices[int(c)])

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [d for d in det_indices if d not in matched_d]
    return matched, unmatched_t, unmatched_d
