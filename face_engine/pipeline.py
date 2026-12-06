"""
pipeline.py — Decoupled Face Detection, Tracking, Anti-Spoofing, FIQA & Vector RAG Pipeline.

Architecture per frame:
    Frame -> FaceEmbedder.detect_faces()      [SCRFD + 5-pt pose & blur gates, every frame]
          -> FaceTracker.update()             [Kalman + ByteTrack track IDs, every frame]
          -> ONLY on uncommitted quality tracks:
               1. FaceLivenessDetector.check()    [MiniFASNetV2 anti-spoof gate]
               2. FaceEmbedder.extract_embedding()[ArcFace / AdaFace 512-d]
               3. FaceQualityAssessor.assess()    [eDifFIQA-T + L2-norm + pose/blur]
               4. FaceRecognizer.classify()       [FAISS quality-weighted RAG + consensus]
          -> Annotator                        [Boxes + LIVE/SPOOF + quality + landmarks]
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

from face_engine.config import (
    COLOR_KNOWN,
    COLOR_LOW_QUALITY,
    COLOR_SCANNING,
    COLOR_SPOOF,
    COLOR_UNKNOWN,
    DATA_DIR,
    DEFAULT_CONFIG,
    RECOGNITION_EVERY_N_FRAMES,
)
from face_engine.embedder import FaceEmbedder, FaceResult
from face_engine.liveness import FaceLivenessDetector, LivenessResult
from face_engine.quality import FaceQualityAssessor, QualityTelemetry
from face_engine.rag_store import FaceRAGStore
from face_engine.recognizer import FaceRecognizer, RecognitionResult
from face_engine.tracker import FaceTracker, TrackedFace
from face_engine.video_source import open_video_source

log = logging.getLogger(__name__)


@dataclass
class SessionContext:
    session_id: str
    tracker: FaceTracker
    recognizer: FaceRecognizer
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    frame_idx: int = 0
    seen_identities: Dict[str, dict] = field(default_factory=dict)
    track_liveness: Dict[int, LivenessResult] = field(default_factory=dict)
    track_quality: Dict[int, QualityTelemetry] = field(default_factory=dict)


class FaceRecognitionPipeline:
    """Thread-safe coordinator sharing ML models and backbone-isolated FAISS stores."""

    def __init__(
        self,
        embedder: Optional[FaceEmbedder] = None,
        rag_store: Optional[FaceRAGStore] = None,
        liveness: Optional[FaceLivenessDetector] = None,
        quality_assessor: Optional[FaceQualityAssessor] = None,
        data_dir: str = DATA_DIR,
    ) -> None:
        self.embedder = embedder or FaceEmbedder()
        self.liveness = liveness or FaceLivenessDetector()
        self.quality_assessor = quality_assessor or FaceQualityAssessor()
        self.data_dir = data_dir
        self._explicit_store = rag_store is not None
        self._stores: Dict[str, FaceRAGStore] = {}

        if rag_store is not None:
            self.rag_store = rag_store
            self._stores[rag_store.backbone] = rag_store
        else:
            bb = getattr(self.embedder, "recognition_backbone", "arcface_r50")
            self.rag_store = FaceRAGStore.for_backbone(self.data_dir, bb)
            self._stores[bb] = self.rag_store

        self._sessions: Dict[str, SessionContext] = {}
        self._lock = threading.RLock()

    def warmup(self) -> Dict[str, bool]:
        """Warm up SCRFD, active recognition backbone, optional Liveness, and optional FIQA."""
        emb_ok = bool(self.embedder.warmup()) if hasattr(self.embedder, "warmup") else False
        live_ok = bool(self.liveness.warmup()) if hasattr(self.liveness, "warmup") else False
        fiqa_ok = bool(self.quality_assessor.warmup()) if hasattr(self.quality_assessor, "warmup") else False
        return {"embedder": emb_ok, "liveness": live_ok, "fiqa": fiqa_ok}

    def set_backbone(self, backbone_name: str) -> dict:
        """Switch recognition backbone and its isolated FAISS RAG namespace cleanly."""
        with self._lock:
            new_bb = self.embedder.set_backbone(backbone_name)
            if not self._explicit_store:
                store = self._stores.get(new_bb)
                if store is None:
                    store = FaceRAGStore.for_backbone(self.data_dir, new_bb)
                    self._stores[new_bb] = store
                self.rag_store = store
            # Reset active sessions so stale tracks don't mix vector spaces
            self._sessions.clear()
            return {
                "backbone": new_bb,
                "stats": self.rag_store.get_stats(),
            }

    def get_or_create_session(self, session_id: str, frame_rate: int = 30) -> SessionContext:
        with self._lock:
            ctx = self._sessions.get(session_id)
            if ctx is None:
                ctx = SessionContext(
                    session_id=session_id,
                    tracker=FaceTracker(frame_rate=frame_rate),
                    recognizer=FaceRecognizer(self.rag_store),
                )
                self._sessions[session_id] = ctx
            ctx.last_used = time.time()
            return ctx

    def close_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            ctx = self._sessions.pop(session_id, None)
            if ctx is None:
                return None
            return {
                "session_id": session_id,
                "frames_processed": ctx.frame_idx,
                "unique_persons": list(ctx.seen_identities.values()),
            }

    def get_session_summary(self, session_id: str) -> Optional[dict]:
        with self._lock:
            ctx = self._sessions.get(session_id)
            if ctx is None:
                return None
            return {
                "session_id": session_id,
                "frames_processed": ctx.frame_idx,
                "unique_persons": list(ctx.seen_identities.values()),
            }

    def process_frame(
        self,
        frame: np.ndarray,
        session_id: str = "default",
        config: Optional[Dict[str, Any]] = None,
        low_fps_mode: bool = False,
        annotate: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Process a single BGR frame within a tracked session."""
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        ctx = self.get_or_create_session(session_id)
        frame_idx = ctx.frame_idx
        ctx.frame_idx += 1

        h, w = frame.shape[:2]
        det_thresh = float(cfg.get("detection_threshold", DEFAULT_CONFIG["detection_threshold"]))
        sim_thresh = float(cfg.get("similarity_threshold", DEFAULT_CONFIG["similarity_threshold"]))
        live_thresh = float(cfg.get("liveness_threshold", DEFAULT_CONFIG["liveness_threshold"]))
        enable_liveness = bool(cfg.get("enable_liveness", DEFAULT_CONFIG["enable_liveness"]))
        auto_enroll = bool(cfg.get("auto_enroll", False))

        # 1. SCRFD detection + 5-pt pose/blur checks (no ArcFace/Liveness yet)
        face_results = self.embedder.detect_faces(frame, det_threshold=det_thresh)
        fr_by_box = [(fr.bbox, fr) for fr in face_results]

        # 2. ByteTrack update
        tracked_faces = ctx.tracker.update(face_results)

        if low_fps_mode and face_results and not tracked_faces:
            for idx, fr in enumerate(face_results):
                tracked_faces.append(
                    TrackedFace(
                        track_id=10000 + idx,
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

        # 3. Decoupled Liveness -> Embedding -> FIQA -> FAISS RAG (ONLY uncommitted tracks)
        do_rec = True if low_fps_mode else (frame_idx % RECOGNITION_EVERY_N_FRAMES == 0)
        results_map: Dict[int, RecognitionResult] = {}
        new_event: Optional[Dict[str, Any]] = None

        for tf in tracked_faces:
            cached = ctx.recognizer.get_cached_result(tf.track_id)
            if ctx.recognizer.is_track_committed(tf.track_id) and cached is not None:
                results_map[tf.track_id] = cached
                continue

            if not tf.is_quality:
                results_map[tf.track_id] = RecognitionResult(
                    status="low_quality",
                    label=f"Low Quality ({tf.quality_score:.2f})",
                )
                continue

            if do_rec:
                # 3a. Anti-spoof liveness gate before biometric matching
                live_res = self.liveness.check(
                    frame, tf.bbox, threshold=live_thresh, enabled=enable_liveness
                )
                ctx.track_liveness[tf.track_id] = live_res
                if not live_res.is_live:
                    rec = ctx.recognizer.classify(
                        track_id=tf.track_id,
                        embedding=None,
                        tracker=ctx.tracker,
                        is_live=False,
                    )
                    results_map[tf.track_id] = rec
                    continue

                # 3b. Extract 512-d embedding from active backbone
                matched_fr = _find_matching_fr(tf.bbox, fr_by_box)
                emb = tf.embedding
                emb_norm = tf.embedding_norm
                if emb is None and matched_fr is not None:
                    emb = self.embedder.extract_embedding(frame, matched_fr)
                    emb_norm = getattr(matched_fr, "embedding_norm", 0.0)
                    tf.embedding = emb
                    tf.embedding_norm = emb_norm

                # 3c. Structured FIQA + pose + norm telemetry
                q_tel = self.quality_assessor.assess(
                    pose_ok=tf.is_frontal,
                    laplacian_var=tf.sharpness,
                    heuristic_quality=tf.quality_score,
                    aligned_crop=tf.aligned_crop,
                    embedding_norm=emb_norm,
                )
                ctx.track_quality[tf.track_id] = q_tel

                if emb is not None:
                    ctx.tracker.add_candidate_sample(
                        tf.track_id,
                        emb,
                        tf.crop,
                        quality_weight=q_tel.combined_quality,
                    )

                # 3d. Temporal consensus + FAISS RAG match
                rec = ctx.recognizer.classify(
                    track_id=tf.track_id,
                    embedding=emb,
                    tracker=ctx.tracker,
                    auto_enroll=auto_enroll,
                    low_fps_mode=low_fps_mode,
                    is_frontal=tf.is_frontal,
                    similarity_threshold=sim_thresh,
                    is_live=True,
                )
                results_map[tf.track_id] = rec

                if rec.status == "recognised" and rec.person_id:
                    self._record_seen(ctx, rec)
                    state = ctx.recognizer._track_states.get(tf.track_id)
                    if state and state.committed_at and (time.time() - state.committed_at) < 0.6:
                        new_event = {
                            "type": "recognised",
                            "person_id": rec.person_id,
                            "label": rec.label,
                            "confidence": rec.confidence,
                            "track_id": tf.track_id,
                            "liveness": live_res.status,
                            "live_score": live_res.live_score,
                            "quality_score": q_tel.combined_quality,
                            "timestamp": time.time(),
                            "thumbnail_url": self.rag_store.get_thumbnail_url(rec.person_id),
                        }
            elif cached is not None:
                results_map[tf.track_id] = cached
            else:
                buf_len = ctx.tracker.get_candidate_buffer_len(tf.track_id)
                results_map[tf.track_id] = RecognitionResult(
                    status="scanning",
                    label=f"Scanning ({buf_len})",
                )

        # 4. Build JSON-serializable detection list
        detections: List[Dict[str, Any]] = []
        for tf in tracked_faces:
            rec = results_map.get(tf.track_id) or RecognitionResult("scanning", "Scanning")
            live_res = ctx.track_liveness.get(tf.track_id)
            q_tel = ctx.track_quality.get(tf.track_id)

            x1, y1, x2, y2 = [int(v) for v in tf.bbox]
            kps_list = (
                [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in tf.kps]
                if tf.kps is not None
                else []
            )
            kps_norm = (
                [[round(float(p[0]) / max(1, w), 4), round(float(p[1]) / max(1, h), 4)] for p in tf.kps]
                if tf.kps is not None
                else []
            )
            detections.append(
                {
                    "track_id": tf.track_id,
                    "bbox": [x1, y1, x2, y2],
                    "bbox_norm": [
                        round(x1 / max(1, w), 4),
                        round(y1 / max(1, h), 4),
                        round(x2 / max(1, w), 4),
                        round(y2 / max(1, h), 4),
                    ],
                    "det_score": round(float(tf.score), 3),
                    "quality_score": round(float(q_tel.combined_quality if q_tel else tf.quality_score), 3),
                    "quality": q_tel.to_dict() if q_tel else {
                        "pose_ok": bool(tf.is_frontal),
                        "laplacian_var": round(float(tf.sharpness), 2),
                        "embedding_norm": round(float(tf.embedding_norm), 3),
                        "fiqa_score": None,
                        "combined_quality": round(float(tf.quality_score), 3),
                    },
                    "liveness": {
                        "status": live_res.status if live_res else "BYPASSED",
                        "is_live": bool(live_res.is_live) if live_res else True,
                        "live_score": float(live_res.live_score) if live_res else 1.0,
                    },
                    "is_quality": bool(tf.is_quality),
                    "is_frontal": bool(tf.is_frontal),
                    "status": rec.status,
                    "label": rec.label,
                    "person_id": rec.person_id,
                    "confidence": round(float(rec.confidence), 3),
                    "role": rec.role,
                    "pending_req_id": rec.pending_req_id,
                    "kps": kps_list,
                    "kps_norm": kps_norm,
                }
            )

        out_frame = (
            self._annotate(frame, tracked_faces, results_map, ctx.track_liveness, ctx.track_quality, cfg)
            if annotate
            else frame
        )
        return out_frame, detections, new_event

    def analyze_image(
        self,
        frame: np.ndarray,
        config: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Run SCRFD + Liveness + FIQA + ArcFace/AdaFace + FAISS RAG retrieval on a single image."""
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        det_thresh = float(cfg.get("detection_threshold", DEFAULT_CONFIG["detection_threshold"]))
        sim_thresh = float(cfg.get("similarity_threshold", DEFAULT_CONFIG["similarity_threshold"]))
        live_thresh = float(cfg.get("liveness_threshold", DEFAULT_CONFIG["liveness_threshold"]))
        enable_liveness = bool(cfg.get("enable_liveness", DEFAULT_CONFIG["enable_liveness"]))

        faces = self.embedder.get_faces(frame, extract_embeddings=True, det_threshold=det_thresh)
        out = frame.copy()
        results: List[Dict[str, Any]] = []

        for idx, fr in enumerate(faces, start=1):
            live_res = self.liveness.check(
                frame, fr.bbox, threshold=live_thresh, enabled=enable_liveness
            )
            q_tel = self.quality_assessor.assess(
                pose_ok=fr.is_frontal,
                laplacian_var=fr.sharpness,
                heuristic_quality=fr.quality_score,
                aligned_crop=fr.aligned_crop,
                embedding_norm=fr.embedding_norm,
            )

            rag_matches: List[dict] = []
            status = "low_quality"
            label = f"Low Quality ({q_tel.combined_quality:.2f})"
            person_id = None
            confidence = 0.0
            role = ""

            if not live_res.is_live:
                status = "spoof"
                label = f"SPOOF ({live_res.live_score:.2f})"
            elif fr.is_quality and fr.embedding is not None:
                rag_matches = self.rag_store.rag_retrieve(fr.embedding, top_k=top_k)
                if rag_matches and rag_matches[0]["similarity"] >= sim_thresh:
                    best = rag_matches[0]
                    status = "recognised"
                    person_id = best["person_id"]
                    label = best["label"]
                    confidence = best["similarity"]
                    role = best.get("role", "")
                else:
                    status = "unknown"
                    label = "Unknown Face"

            color = _status_color(status)
            x1, y1, x2, y2 = [int(v) for v in fr.bbox]
            live_tag = f" [{live_res.status}]" if live_res.enabled else ""
            text = (
                f"{label} ({int(confidence * 100)}%){live_tag}"
                if status == "recognised"
                else f"{label}{live_tag if status != 'spoof' else ''}"
            )
            _draw_box_and_label(out, x1, y1, x2, y2, text, color)
            if cfg.get("draw_landmarks", True) and fr.kps is not None:
                _draw_landmarks(out, fr.kps)

            results.append(
                {
                    "face_index": idx,
                    "bbox": [x1, y1, x2, y2],
                    "det_score": round(float(fr.score), 3),
                    "quality_score": q_tel.combined_quality,
                    "quality": q_tel.to_dict(),
                    "liveness": {
                        "status": live_res.status,
                        "is_live": live_res.is_live,
                        "live_score": live_res.live_score,
                        "spoof_print_score": live_res.spoof_print_score,
                        "spoof_replay_score": live_res.spoof_replay_score,
                    },
                    "sharpness": round(float(fr.sharpness), 1),
                    "is_quality": bool(fr.is_quality),
                    "is_frontal": bool(fr.is_frontal),
                    "status": status,
                    "label": label,
                    "person_id": person_id,
                    "confidence": round(float(confidence), 3),
                    "role": role,
                    "rag_matches": rag_matches,
                }
            )

        return out, results

    def run_on_video(
        self,
        input_source: Any,
        session_id: str,
        config: Optional[Dict[str, Any]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> Generator[Tuple[np.ndarray, List[Dict[str, Any]], Optional[Dict[str, Any]]], None, None]:
        """Stream annotated frames from any video file, server camera, or stream URL."""
        cap = open_video_source(input_source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1 or fps > 120:
            fps = 30.0
        self.get_or_create_session(session_id, frame_rate=int(round(fps)))

        is_live = getattr(
            cap,
            "is_live",
            isinstance(input_source, int)
            or str(input_source).isdigit()
            or hasattr(input_source, "read")
            or str(input_source).startswith(("rtsp://", "http://", "https://")),
        )
        frame_delay = 0.0 if is_live else max(0.0, 1.0 / min(fps, 30.0) * 0.5)

        try:
            while cap.isOpened():
                if stop_event and stop_event.is_set():
                    break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                t0 = time.perf_counter()
                annotated, detections, event = self.process_frame(
                    frame=frame,
                    session_id=session_id,
                    config=config,
                    annotate=True,
                )
                yield annotated, detections, event
                if frame_delay > 0:
                    elapsed = time.perf_counter() - t0
                    if elapsed < frame_delay:
                        time.sleep(frame_delay - elapsed)
        finally:
            cap.release()

    def _record_seen(self, ctx: SessionContext, rec: RecognitionResult) -> None:
        if not rec.person_id:
            return
        now = time.time()
        entry = ctx.seen_identities.get(rec.person_id)
        if entry is None:
            ctx.seen_identities[rec.person_id] = {
                "person_id": rec.person_id,
                "label": rec.label,
                "confidence": rec.confidence,
                "first_seen": now,
                "last_seen": now,
                "thumbnail_url": self.rag_store.get_thumbnail_url(rec.person_id),
            }
        else:
            entry["label"] = rec.label
            entry["last_seen"] = now
            entry["confidence"] = max(entry["confidence"], rec.confidence)

    def _annotate(
        self,
        frame: np.ndarray,
        tracked_faces: List[TrackedFace],
        results_map: Dict[int, RecognitionResult],
        track_liveness: Dict[int, LivenessResult],
        track_quality: Dict[int, QualityTelemetry],
        cfg: Dict[str, Any],
    ) -> np.ndarray:
        out = frame.copy()
        draw_kps = bool(cfg.get("draw_landmarks", True))
        draw_tid = bool(cfg.get("draw_track_id", True))
        draw_hud = bool(cfg.get("draw_hud", True))

        for tf in tracked_faces:
            rec = results_map.get(tf.track_id)
            live_res = track_liveness.get(tf.track_id)
            q_tel = track_quality.get(tf.track_id)
            status = rec.status if rec else "scanning"
            color = _status_color(status)

            if status == "recognised" and rec is not None:
                pct = int(rec.confidence * 100)
                base = f"{rec.label} ({pct}%)" if pct > 0 else rec.label
            elif rec is not None:
                base = rec.label
            else:
                base = "Scanning"

            tags = []
            if live_res and live_res.enabled and status != "spoof":
                tags.append(live_res.status)
            if q_tel:
                tags.append(f"Q:{q_tel.combined_quality:.2f}")
            suffix = f" [{' | '.join(tags)}]" if tags else ""

            label = f"#{tf.track_id} {base}{suffix}" if draw_tid else f"{base}{suffix}"
            x1, y1, x2, y2 = [int(v) for v in tf.bbox]
            _draw_box_and_label(out, x1, y1, x2, y2, label, color)
            if draw_kps and tf.kps is not None:
                _draw_landmarks(out, tf.kps)

        if draw_hud:
            stats = self.rag_store.get_stats()
            bb = getattr(self.embedder, "recognition_backbone", "arcface_r50")
            hud = (
                f"SCRFD + ByteTrack + {bb} + FAISS | "
                f"Faces: {len(tracked_faces)} | Gallery: {stats['total_identities']}"
            )
            cv2.rectangle(out, (8, 8), (8 + len(hud) * 8 + 16, 34), (15, 23, 42), -1)
            cv2.putText(out, hud, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (226, 232, 240), 1, cv2.LINE_AA)

        return out


# ── Drawing & Matching Helpers ────────────────────────────────────────────────

def _find_matching_fr(bbox: np.ndarray, fr_by_box: List[Tuple[np.ndarray, FaceResult]]) -> Optional[FaceResult]:
    for fr_box, fr in fr_by_box:
        if np.array_equal(bbox, fr_box):
            return fr
    return None


def _status_color(status: str) -> Tuple[int, int, int]:
    if status == "recognised":
        return COLOR_KNOWN
    if status == "scanning":
        return COLOR_SCANNING
    if status == "unknown":
        return COLOR_UNKNOWN
    if status == "spoof":
        return COLOR_SPOOF
    return COLOR_LOW_QUALITY


def _draw_box_and_label(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: Tuple[int, int, int],
) -> None:
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thick = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
    ly1 = max(0, y1 - th - baseline - 8)
    ly2 = y1
    lx2 = min(img.shape[1], x1 + tw + 10)
    cv2.rectangle(img, (x1, ly1), (lx2, ly2), color, -1)
    cv2.putText(img, label, (x1 + 5, ly2 - baseline - 3), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def _draw_landmarks(img: np.ndarray, kps: np.ndarray) -> None:
    for pt in kps:
        cx, cy = int(round(float(pt[0]))), int(round(float(pt[1])))
        cv2.circle(img, (cx, cy), 2, (56, 189, 248), -1, cv2.LINE_AA)
