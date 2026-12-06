"""
app.py — Standalone FastAPI Server for Deep Learning Face Detection, Tracking & Vector RAG.

Supports:
    - Browser Webcam (real-time WebSocket frame detection + canvas overlay)
    - Server-Connected Cameras (/dev/video*, USB cams, or stream URLs)
    - Video File Upload (.mp4, .avi, .mov, .mkv, .webm)
    - Single Image Detection & FAISS Vector RAG Top-K Retrieval
    - Local FAISS Identity Gallery & 1-Click Pending Unknown Enrollment
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from functools import partial
from typing import Any, Deque, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from face_engine.config import (
    DEFAULT_CONFIG,
    DETECTION_THRESHOLD,
    MODEL_PACK,
    RESEARCH_RESULTS_DIR,
    SIMILARITY_THRESHOLD,
    UPLOAD_DIR,
    WARMUP_ON_START,
)
from face_engine.pipeline import FaceRecognitionPipeline
from face_engine.video_source import ThreadedCamera, discover_server_cameras

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("face_app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(RESEARCH_RESULTS_DIR, exist_ok=True)

ALLOWED_VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


class StreamConnectRequest(BaseModel):
    source: str  # e.g. "0", "/dev/video0", "rtsp://...", "http://..."


class IdentityUpdateRequest(BaseModel):
    label: Optional[str] = None
    role: Optional[str] = None
    notes: Optional[str] = None


class PendingApproveRequest(BaseModel):
    label: str
    role: str = ""
    notes: str = ""


class BackboneSwitchRequest(BaseModel):
    backbone: str


def create_app(pipeline: Optional[FaceRecognitionPipeline] = None) -> FastAPI:
    """App factory so tests can inject a custom/mocked FaceRecognitionPipeline."""
    fr_pipeline = pipeline or FaceRecognitionPipeline()

    # Active server streams, uploaded videos, and per-session recent events
    server_streams: Dict[str, ThreadedCamera] = {}
    stream_meta: Dict[str, dict] = {}
    uploaded_videos: Dict[str, dict] = {}
    stop_events: Dict[str, threading.Event] = {}
    session_events: Dict[str, Deque[dict]] = {}
    state_lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if WARMUP_ON_START:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, fr_pipeline.warmup)
        try:
            yield
        finally:
            with state_lock:
                for ev in stop_events.values():
                    ev.set()
                for cam in server_streams.values():
                    try:
                        cam.release()
                    except Exception:
                        pass
                server_streams.clear()

    app = FastAPI(
        title="Deep Learning Face Recognition & RAG",
        description="SCRFD + ByteTrack + ArcFace + FAISS Vector RAG",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.pipeline = fr_pipeline

    def _push_event(session_id: str, event: Optional[dict]) -> None:
        if not event:
            return
        with state_lock:
            q = session_events.setdefault(session_id, deque(maxlen=50))
            q.appendleft(event)

    def _parse_source(raw: str) -> Any:
        val = raw.strip()
        if val.startswith("/dev/video") and val.replace("/dev/video", "").isdigit():
            return int(val.replace("/dev/video", ""))
        if val.isdigit():
            return int(val)
        return val

    # ── Health & Tech Stack ───────────────────────────────────────────────────

    @app.get("/api/health")
    def health():
        stats = fr_pipeline.rag_store.get_stats()
        backbones = (
            fr_pipeline.embedder.available_backbones()
            if hasattr(fr_pipeline.embedder, "available_backbones")
            else []
        )
        return {
            "status": "ok",
            "models": {
                "pack": MODEL_PACK,
                "detector": "SCRFD",
                "embedder": getattr(fr_pipeline.embedder, "recognition_backbone", "arcface_r50"),
                "available_backbones": backbones,
                "tracker": "ByteTrack (Kalman + Hungarian)",
                "liveness_available": fr_pipeline.liveness.is_available,
                "liveness_loaded": fr_pipeline.liveness.is_loaded,
                "fiqa_available": fr_pipeline.quality_assessor.is_available,
                "fiqa_loaded": fr_pipeline.quality_assessor.is_loaded,
                "vector_rag": stats["index_type"],
                "loaded": fr_pipeline.embedder.is_loaded,
                "provider": fr_pipeline.embedder.active_provider,
            },
            "defaults": {
                "detection_threshold": DETECTION_THRESHOLD,
                "similarity_threshold": SIMILARITY_THRESHOLD,
                "enable_liveness": DEFAULT_CONFIG["enable_liveness"],
            },
            "gallery": stats,
        }

    @app.post("/api/pipeline/backbone")
    def switch_backbone(body: BackboneSwitchRequest):
        try:
            res = fr_pipeline.set_backbone(body.backbone)
            return {"status": "ok", **res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── Server-Connected Cameras & Live Streams ───────────────────────────────

    @app.get("/api/cameras")
    def list_server_cameras():
        cameras = discover_server_cameras()
        return {"cameras": cameras}

    @app.post("/api/streams/connect")
    async def connect_server_stream(req: StreamConnectRequest):
        raw = req.source.strip()
        if not raw:
            raise HTTPException(status_code=400, detail="Camera index or stream URL is required.")
        parsed_src = _parse_source(raw)

        def _open():
            cam = ThreadedCamera(parsed_src)
            if not cam.isOpened():
                cam.release()
                return None, 0, 0
            cam.start()
            for _ in range(30):
                ok, frame = cam.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    return cam, w, h
                time.sleep(0.1)
            w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            return cam, w, h

        loop = asyncio.get_running_loop()
        try:
            cam, width, height = await asyncio.wait_for(
                loop.run_in_executor(None, _open), timeout=12.0
            )
        except asyncio.TimeoutError:
            raise HTTPException(status_code=408, detail="Timed out connecting to camera/stream.")

        if cam is None:
            raise HTTPException(
                status_code=400,
                detail=f"Could not open camera or stream source '{raw}'.",
            )

        stream_id = uuid.uuid4().hex[:10]
        with state_lock:
            server_streams[stream_id] = cam
            stream_meta[stream_id] = {
                "stream_id": stream_id,
                "source": raw,
                "width": width,
                "height": height,
            }
        return stream_meta[stream_id]

    @app.get("/api/streams/{stream_id}/feed")
    def stream_server_feed(
        stream_id: str,
        session_id: Optional[str] = None,
        auto_enroll: bool = False,
        enable_liveness: bool = DEFAULT_CONFIG["enable_liveness"],
        sim_thresh: float = SIMILARITY_THRESHOLD,
        det_thresh: float = DETECTION_THRESHOLD,
        draw_landmarks: bool = True,
        draw_track_id: bool = True,
    ):
        with state_lock:
            cam = server_streams.get(stream_id)
        if cam is None:
            raise HTTPException(status_code=404, detail="Stream not found.")

        sid = session_id or f"stream_{stream_id}"
        stop_ev = threading.Event()
        with state_lock:
            prev_ev = stop_events.get(sid)
            if prev_ev:
                prev_ev.set()
            stop_events[sid] = stop_ev

        cfg = {
            **DEFAULT_CONFIG,
            "auto_enroll": auto_enroll,
            "enable_liveness": enable_liveness,
            "similarity_threshold": sim_thresh,
            "detection_threshold": det_thresh,
            "draw_landmarks": draw_landmarks,
            "draw_track_id": draw_track_id,
        }

        def _gen():
            try:
                for frame, _, ev in fr_pipeline.run_on_video(
                    input_source=cam,
                    session_id=sid,
                    config=cfg,
                    stop_event=stop_ev,
                ):
                    _push_event(sid, ev)
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if not ok:
                        continue
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + buf.tobytes()
                        + b"\r\n"
                    )
            finally:
                stop_ev.set()

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/streams/{stream_id}/snapshot")
    def snapshot_enroll_from_stream(
        stream_id: str,
        label: Optional[str] = None,
        role: str = "",
        notes: str = "",
    ):
        with state_lock:
            cam = server_streams.get(stream_id)
        if cam is None:
            raise HTTPException(status_code=404, detail="Stream not found.")
        ok, frame = cam.read()
        if not ok or frame is None:
            raise HTTPException(status_code=503, detail="No frame available from stream.")
        return _enroll_from_bgr(fr_pipeline, frame, label=label, role=role, notes=notes)

    @app.delete("/api/streams/{stream_id}")
    def disconnect_server_stream(stream_id: str, session_id: Optional[str] = None):
        sid = session_id or f"stream_{stream_id}"
        with state_lock:
            ev = stop_events.pop(sid, None)
            if ev:
                ev.set()
            cam = server_streams.pop(stream_id, None)
            stream_meta.pop(stream_id, None)
        if cam:
            cam.release()
        fr_pipeline.close_session(sid)
        return {"status": "closed", "stream_id": stream_id}

    # ── Video File Upload & Streaming ─────────────────────────────────────────

    @app.post("/api/videos/upload")
    async def upload_video(file: UploadFile = File(...)):
        fname = (file.filename or "").lower()
        if not fname.endswith(ALLOWED_VIDEO_EXTS):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format. Allowed: {', '.join(ALLOWED_VIDEO_EXTS)}",
            )
        video_id = uuid.uuid4().hex[:10]
        ext = os.path.splitext(fname)[1]
        save_path = os.path.join(UPLOAD_DIR, f"{video_id}{ext}")

        with open(save_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                f.write(chunk)

        cap = cv2.VideoCapture(save_path)
        ok, _ = cap.read()
        if not ok:
            cap.release()
            os.remove(save_path)
            raise HTTPException(status_code=400, detail="Could not decode uploaded video file.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()

        meta = {
            "video_id": video_id,
            "filename": file.filename,
            "path": save_path,
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration_sec": round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0,
        }
        with state_lock:
            uploaded_videos[video_id] = meta
        return {k: v for k, v in meta.items() if k != "path"}

    @app.get("/api/videos/{video_id}/stream")
    def stream_uploaded_video(
        video_id: str,
        session_id: Optional[str] = None,
        auto_enroll: bool = False,
        enable_liveness: bool = DEFAULT_CONFIG["enable_liveness"],
        sim_thresh: float = SIMILARITY_THRESHOLD,
        det_thresh: float = DETECTION_THRESHOLD,
        draw_landmarks: bool = True,
        draw_track_id: bool = True,
    ):
        with state_lock:
            meta = uploaded_videos.get(video_id)
        if not meta or not os.path.exists(meta["path"]):
            raise HTTPException(status_code=404, detail="Uploaded video not found.")

        sid = session_id or f"video_{video_id}"
        stop_ev = threading.Event()
        with state_lock:
            prev_ev = stop_events.get(sid)
            if prev_ev:
                prev_ev.set()
            stop_events[sid] = stop_ev
            session_events[sid] = deque(maxlen=50)

        fr_pipeline.close_session(sid)
        cfg = {
            **DEFAULT_CONFIG,
            "auto_enroll": auto_enroll,
            "enable_liveness": enable_liveness,
            "similarity_threshold": sim_thresh,
            "detection_threshold": det_thresh,
            "draw_landmarks": draw_landmarks,
            "draw_track_id": draw_track_id,
        }

        def _gen():
            try:
                for frame, _, ev in fr_pipeline.run_on_video(
                    input_source=meta["path"],
                    session_id=sid,
                    config=cfg,
                    stop_event=stop_ev,
                ):
                    _push_event(sid, ev)
                    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if not ok:
                        continue
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + buf.tobytes()
                        + b"\r\n"
                    )
            finally:
                stop_ev.set()

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/videos/{video_id}/stop")
    def stop_video_stream(video_id: str, session_id: Optional[str] = None):
        sid = session_id or f"video_{video_id}"
        with state_lock:
            ev = stop_events.get(sid)
            if ev:
                ev.set()
        return {"status": "stopped", "session_id": sid}

    # ── Single Image Detection & Vector RAG Search ────────────────────────────

    @app.post("/api/detect/image")
    async def detect_image(
        file: UploadFile = File(...),
        sim_thresh: float = Form(SIMILARITY_THRESHOLD),
        det_thresh: float = Form(DETECTION_THRESHOLD),
        enable_liveness: bool = Form(DEFAULT_CONFIG["enable_liveness"]),
        draw_landmarks: bool = Form(True),
        top_k: int = Form(5),
    ):
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Could not decode image file.")

        cfg = {
            **DEFAULT_CONFIG,
            "similarity_threshold": sim_thresh,
            "detection_threshold": det_thresh,
            "enable_liveness": enable_liveness,
            "draw_landmarks": draw_landmarks,
        }
        loop = asyncio.get_running_loop()
        annotated, detections = await loop.run_in_executor(
            None, partial(fr_pipeline.analyze_image, frame, config=cfg, top_k=top_k)
        )
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        return {
            "width": frame.shape[1],
            "height": frame.shape[0],
            "face_count": len(detections),
            "detections": detections,
            "annotated_image": f"data:image/jpeg;base64,{b64}",
            "stats": fr_pipeline.rag_store.get_stats(),
        }

    # ── Browser Webcam WebSocket ──────────────────────────────────────────────

    @app.websocket("/ws/detect/{session_id}")
    async def websocket_detect(websocket: WebSocket, session_id: str):
        await websocket.accept()
        cfg = dict(DEFAULT_CONFIG)
        loop = asyncio.get_running_loop()
        fr_pipeline.get_or_create_session(session_id)

        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if "text" in message and message["text"]:
                    try:
                        payload = json.loads(message["text"])
                        if isinstance(payload, dict) and payload.get("type") == "config":
                            for k in (
                                "auto_enroll",
                                "enable_liveness",
                                "similarity_threshold",
                                "detection_threshold",
                                "draw_landmarks",
                                "draw_track_id",
                            ):
                                if k in payload:
                                    cfg[k] = payload[k]
                            continue
                    except json.JSONDecodeError:
                        continue

                raw_bytes = message.get("bytes")
                if not raw_bytes:
                    continue

                arr = np.frombuffer(raw_bytes, np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                t0 = time.perf_counter()
                _, detections, ev = await loop.run_in_executor(
                    None,
                    lambda: fr_pipeline.process_frame(
                        frame=frame,
                        session_id=session_id,
                        config=cfg,
                        annotate=False,
                    ),
                )
                proc_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                _push_event(session_id, ev)

                await websocket.send_json(
                    {
                        "detections": detections,
                        "event": ev,
                        "proc_ms": proc_ms,
                        "stats": fr_pipeline.rag_store.get_stats(),
                    }
                )
        except WebSocketDisconnect:
            pass
        finally:
            fr_pipeline.close_session(session_id)

    # ── Session Events & Summary ──────────────────────────────────────────────

    @app.get("/api/sessions/{session_id}/events")
    def get_session_events(session_id: str):
        with state_lock:
            events = list(session_events.get(session_id, []))
        summary = fr_pipeline.get_session_summary(session_id)
        return {
            "session_id": session_id,
            "events": events,
            "summary": summary,
            "stats": fr_pipeline.rag_store.get_stats(),
        }

    # ── FAISS Vector RAG Identity Gallery ─────────────────────────────────────

    @app.get("/api/identities")
    def list_identities():
        return {
            "identities": fr_pipeline.rag_store.list_identities(),
            "stats": fr_pipeline.rag_store.get_stats(),
        }

    @app.post("/api/identities/enroll")
    async def enroll_identity(
        file: UploadFile = File(...),
        label: Optional[str] = Form(None),
        role: str = Form(""),
        notes: str = Form(""),
    ):
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, partial(_enroll_from_bgr, fr_pipeline, img, label=label, role=role, notes=notes)
        )

    @app.post("/api/identities/{person_id}/add-photo")
    async def add_photo_to_identity(person_id: str, file: UploadFile = File(...)):
        if fr_pipeline.rag_store.get_identity(person_id) is None:
            raise HTTPException(status_code=404, detail="Identity not found.")
        raw = await file.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image.")

        loop = asyncio.get_running_loop()
        faces = await loop.run_in_executor(
            None, partial(fr_pipeline.embedder.get_faces, img, extract_embeddings=True)
        )
        usable = [f for f in faces if f.embedding is not None]
        if not usable:
            raise HTTPException(status_code=422, detail="No clear face detected in photo.")

        best = max(usable, key=lambda f: f.quality_score)
        q_tel = fr_pipeline.quality_assessor.assess(
            pose_ok=best.is_frontal,
            laplacian_var=best.sharpness,
            heuristic_quality=best.quality_score,
            aligned_crop=best.aligned_crop,
            embedding_norm=best.embedding_norm,
        )
        fr_pipeline.rag_store.append_embeddings(
            person_id,
            best.embedding.reshape(1, -1),
            face_crops=[best.crop],
            quality_weights=np.array([q_tel.combined_quality], dtype=np.float32),
        )
        return {
            "status": "updated",
            "identity": fr_pipeline.rag_store.get_identity(person_id),
        }

    @app.patch("/api/identities/{person_id}")
    def update_identity(person_id: str, body: IdentityUpdateRequest):
        updated = fr_pipeline.rag_store.update_identity(
            person_id,
            label=body.label,
            role=body.role,
            notes=body.notes,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Identity not found.")
        return {"status": "updated", "identity": updated}

    @app.delete("/api/identities/{person_id}")
    def delete_identity(person_id: str):
        if not fr_pipeline.rag_store.delete_identity(person_id):
            raise HTTPException(status_code=404, detail="Identity not found.")
        return {"status": "deleted", "person_id": person_id}

    @app.get("/api/identities/{person_id}/image/{index}")
    def get_identity_image(person_id: str, index: int = 1):
        path = fr_pipeline.rag_store.get_crop_path(person_id, index)
        if not path:
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        return FileResponse(path, media_type="image/jpeg")

    # ── Pending Unknown Faces ─────────────────────────────────────────────────

    @app.get("/api/pending")
    def list_pending():
        return {"pending": fr_pipeline.rag_store.list_pending()}

    @app.get("/api/pending/{req_id}/image")
    def get_pending_image(req_id: str):
        path = fr_pipeline.rag_store.get_pending_crop_path(req_id)
        if not path:
            raise HTTPException(status_code=404, detail="Pending face image not found.")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/pending/{req_id}/approve")
    def approve_pending(req_id: str, body: PendingApproveRequest):
        pid = fr_pipeline.rag_store.approve_pending(
            req_id, label=body.label, role=body.role, notes=body.notes
        )
        if not pid:
            raise HTTPException(status_code=404, detail="Pending face not found.")
        return {
            "status": "approved",
            "person_id": pid,
            "identity": fr_pipeline.rag_store.get_identity(pid),
        }

    @app.delete("/api/pending/{req_id}")
    def reject_pending(req_id: str):
        if not fr_pipeline.rag_store.reject_pending(req_id):
            raise HTTPException(status_code=404, detail="Pending face not found.")
        return {"status": "dismissed", "req_id": req_id}

    # ── Research & Metrics Endpoints ──────────────────────────────────────────

    @app.get("/api/research/latest")
    def get_latest_research():
        metrics_path = os.path.join(RESEARCH_RESULTS_DIR, "metrics.json")
        if not os.path.exists(metrics_path):
            return {
                "available": False,
                "message": "No research results yet. Run: python -m research.run_experiments --download-sample --quick",
                "metrics": None,
                "plots": [],
            }
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed reading metrics.json: {exc}")

        plots = sorted(
            f"/research_results/{fname}"
            for fname in os.listdir(RESEARCH_RESULTS_DIR)
            if fname.lower().endswith(".png")
        )
        return {
            "available": True,
            "metrics": data,
            "plots": plots,
            "report_url": "/research_results/RESEARCH_REPORT.md"
            if os.path.exists(os.path.join(RESEARCH_RESULTS_DIR, "RESEARCH_REPORT.md"))
            else None,
        }

    @app.post("/api/research/refresh")
    async def refresh_research_latency():
        """Run quick geometry & per-stage latency profiler on cached dataset."""
        try:
            from research.run_experiments import run_all
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail=f"Research dependencies missing (install requirements-research.txt): {exc}",
            )

        loop = asyncio.get_running_loop()
        try:
            metrics = await loop.run_in_executor(
                None,
                partial(run_all, download_sample=False, quick=True, only={"exp5"}),
            )
            return {"status": "ok", "elapsed_sec": metrics.get("elapsed_sec")}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── Static Frontend ───────────────────────────────────────────────────────

    @app.get("/")
    def index():
        idx_path = os.path.join(STATIC_DIR, "index.html")
        if not os.path.exists(idx_path):
            return Response("UI not found", status_code=404)
        return FileResponse(idx_path)

    app.mount("/research_results", StaticFiles(directory=RESEARCH_RESULTS_DIR), name="research_results")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def _enroll_from_bgr(
    pipeline: FaceRecognitionPipeline,
    frame: np.ndarray,
    label: Optional[str],
    role: str = "",
    notes: str = "",
) -> dict:
    faces = pipeline.embedder.get_faces(frame, extract_embeddings=True)
    quality_faces = [f for f in faces if f.is_quality and f.embedding is not None]
    if not quality_faces:
        # Fallback if image is slightly soft but has a clear detected face with landmarks
        quality_faces = [f for f in faces if f.embedding is not None]
    if not quality_faces:
        raise HTTPException(
            status_code=422,
            detail="No clear face detected. Use a well-lit, front-facing photo.",
        )
    best = max(quality_faces, key=lambda f: f.quality_score)
    q_tel = pipeline.quality_assessor.assess(
        pose_ok=best.is_frontal,
        laplacian_var=best.sharpness,
        heuristic_quality=best.quality_score,
        aligned_crop=best.aligned_crop,
        embedding_norm=best.embedding_norm,
    )
    pid = pipeline.rag_store.add_identity(
        embeddings=best.embedding.reshape(1, -1),
        label=label,
        face_crops=[best.crop],
        role=role,
        notes=notes,
        quality_weights=np.array([q_tel.combined_quality], dtype=np.float32),
    )
    return {
        "status": "registered",
        "person_id": pid,
        "identity": pipeline.rag_store.get_identity(pid),
        "stats": pipeline.rag_store.get_stats(),
    }


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), reload=False)
