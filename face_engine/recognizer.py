"""
recognizer.py — Temporal consensus face recognizer backed by FaceRAGStore (FAISS).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional

import numpy as np

from face_engine.config import (
    CANDIDATE_MIN_EMBEDDINGS,
    CONSENSUS_MIN_VOTES,
    MARGIN_THRESHOLD,
    PENDING_SIMILARITY_THRESHOLD,
    SIMILARITY_THRESHOLD,
    TEMPORAL_WINDOW_SIZE,
)
from face_engine.rag_store import FaceRAGStore

log = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Classification output for a single tracked face."""

    status: str                           # "recognised" | "scanning" | "unknown" | "low_quality" | "spoof"
    label: str
    person_id: Optional[str] = None
    confidence: float = 0.0
    role: str = ""
    pending_req_id: Optional[str] = None


@dataclass
class TrackState:
    track_id: int
    vote_window: Deque[Optional[str]] = field(
        default_factory=lambda: deque(maxlen=TEMPORAL_WINDOW_SIZE)
    )
    committed_status: Optional[str] = None
    committed_person_id: Optional[str] = None
    committed_label: Optional[str] = None
    committed_confidence: float = 0.0
    committed_role: str = ""
    committed_at: Optional[float] = None
    last_result: Optional[RecognitionResult] = None


class FaceRecognizer:
    """Stateful per-session recognizer combining FAISS Vector RAG + temporal voting."""

    def __init__(self, rag_store: FaceRAGStore) -> None:
        self._store = rag_store
        self._track_states: Dict[int, TrackState] = {}

    def is_track_committed(self, track_id: int) -> bool:
        state = self._track_states.get(track_id)
        return bool(state and state.committed_person_id)

    def get_cached_result(self, track_id: int) -> Optional[RecognitionResult]:
        state = self._track_states.get(track_id)
        if not state:
            return None
        if state.committed_person_id:
            meta = self._store.get_identity(state.committed_person_id)
            if meta is None:
                self.forget_track(track_id)
                return None
            return RecognitionResult(
                status=state.committed_status or "recognised",
                label=meta.get("label", state.committed_label or state.committed_person_id),
                person_id=state.committed_person_id,
                confidence=state.committed_confidence,
                role=meta.get("role", ""),
            )
        return state.last_result

    def classify(
        self,
        track_id: int,
        embedding: Optional[np.ndarray],
        tracker,
        auto_enroll: bool = False,
        low_fps_mode: bool = False,
        is_frontal: bool = True,
        similarity_threshold: Optional[float] = None,
        is_live: bool = True,
    ) -> RecognitionResult:
        state = self._get_or_create_state(track_id)
        sim_thresh = SIMILARITY_THRESHOLD if similarity_threshold is None else float(similarity_threshold)

        # Anti-spoof gate: block recognition & enrollment when classified SPOOF
        if not is_live:
            result = RecognitionResult(status="spoof", label="SPOOF Detected")
            state.last_result = result
            return result

        cached = self.get_cached_result(track_id)
        if state.committed_person_id and cached is not None:
            return cached

        min_n = 1 if low_fps_mode else CANDIDATE_MIN_EMBEDDINGS

        if embedding is None:
            if state.last_result:
                return state.last_result
            buf_len = tracker.get_candidate_buffer_len(track_id)
            return RecognitionResult(
                status="scanning",
                label=f"Scanning ({buf_len}/{min_n})",
            )

        # 1. Single-frame FAISS search + margin check
        hits = self._store.search(embedding, top_k=5)
        vote: Optional[str] = None
        best_conf = 0.0
        if hits:
            best_pid, _, best_score = hits[0]
            if best_score >= sim_thresh:
                if len(hits) == 1 or (best_score - hits[1][2]) >= MARGIN_THRESHOLD:
                    vote = best_pid
                    best_conf = round(float(best_score), 3)

        state.vote_window.append(vote)
        consensus_pid = vote if low_fps_mode else self._evaluate_consensus(state)

        if consensus_pid is not None:
            meta = self._store.get_identity(consensus_pid) or {}
            label = meta.get("label", consensus_pid)
            role = meta.get("role", "")
            self._commit(state, "recognised", consensus_pid, label, best_conf, role, tracker, track_id)
            self._store.record_appearance(consensus_pid)
            result = RecognitionResult("recognised", label, consensus_pid, best_conf, role=role)
            state.last_result = result
            return result

        # 2. Candidate buffer quality-weighted prototype check
        candidate_data = tracker.get_candidate_embeddings(track_id, min_samples=min_n)
        if candidate_data is not None and not tracker.is_identified(track_id):
            if len(candidate_data) == 3:
                emb_matrix, crops, weights = candidate_data
            else:
                emb_matrix, crops = candidate_data
                weights = np.ones((emb_matrix.shape[0],), dtype=np.float32)

            proto_emb = FaceRAGStore.compute_prototype(emb_matrix, weights=weights, weighted=True)
            hits2 = self._store.search(proto_emb, top_k=3)

            if hits2 and hits2[0][2] >= sim_thresh:
                best_pid2, _, best_score2 = hits2[0]
                meta2 = self._store.get_identity(best_pid2) or {}
                label2 = meta2.get("label", best_pid2)
                role2 = meta2.get("role", "")
                conf2 = round(float(best_score2), 3)
                self._commit(state, "recognised", best_pid2, label2, conf2, role2, tracker, track_id)
                self._store.record_appearance(best_pid2)
                result = RecognitionResult("recognised", label2, best_pid2, conf2, role=role2)
                state.last_result = result
                return result

            if auto_enroll and is_frontal:
                new_pid = self._store.add_identity(
                    embeddings=emb_matrix,
                    face_crops=crops[:3],
                    quality_weights=weights,
                )
                meta_new = self._store.get_identity(new_pid) or {}
                new_label = meta_new.get("label", new_pid)
                self._commit(state, "recognised", new_pid, new_label, 1.0, "", tracker, track_id)
                self._store.record_appearance(new_pid)
                result = RecognitionResult("recognised", new_label, new_pid, 1.0)
                state.last_result = result
                return result

            if is_frontal:
                pending_matches = self._store.search_pending(
                    proto_emb, threshold=PENDING_SIMILARITY_THRESHOLD
                )
                if pending_matches:
                    req_id = pending_matches[0][0]
                    self._store.append_to_pending(req_id, emb_matrix, crops[:3])
                else:
                    req_id = self._store.add_pending(embeddings=emb_matrix, crops=crops[:3])
                tracker.clear_candidate_buffer(track_id)
                result = RecognitionResult(
                    status="unknown",
                    label="Unknown Face",
                    pending_req_id=req_id,
                )
                state.last_result = result
                return result

            result = RecognitionResult(status="unknown", label="Unknown (Non-Frontal)")
            state.last_result = result
            return result

        buf_len = tracker.get_candidate_buffer_len(track_id)
        result = RecognitionResult(
            status="scanning",
            label=f"Scanning ({buf_len}/{min_n})",
        )
        state.last_result = result
        return result

    def forget_track(self, track_id: int) -> None:
        self._track_states.pop(track_id, None)

    def _get_or_create_state(self, track_id: int) -> TrackState:
        if track_id not in self._track_states:
            self._track_states[track_id] = TrackState(track_id=track_id)
        return self._track_states[track_id]

    def _commit(
        self,
        state: TrackState,
        status: str,
        pid: str,
        label: str,
        confidence: float,
        role: str,
        tracker,
        track_id: int,
    ) -> None:
        state.committed_status = status
        state.committed_person_id = pid
        state.committed_label = label
        state.committed_confidence = confidence
        state.committed_role = role
        state.committed_at = time.time()
        tracker.clear_candidate_buffer(track_id)
        tracker.mark_identified(track_id)

    @staticmethod
    def _evaluate_consensus(state: TrackState) -> Optional[str]:
        window = list(state.vote_window)
        if len(window) < CONSENSUS_MIN_VOTES:
            return None
        counts: Dict[str, int] = {}
        for vote in window:
            if vote is not None:
                counts[vote] = counts.get(vote, 0) + 1
        if not counts:
            return None
        best_pid = max(counts, key=counts.__getitem__)
        return best_pid if counts[best_pid] >= CONSENSUS_MIN_VOTES else None
