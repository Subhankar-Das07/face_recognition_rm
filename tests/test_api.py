"""Integration tests for FastAPI endpoints, video parsing, and WebSocket detection."""

import tempfile
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import create_app
from face_engine.embedder import FaceResult
from face_engine.liveness import FaceLivenessDetector
from face_engine.pipeline import FaceRecognitionPipeline
from face_engine.quality import FaceQualityAssessor
from face_engine.rag_store import FaceRAGStore


class _MockEmbedder:
    """Deterministic lightweight embedder for fast offline API tests."""

    def __init__(self):
        self.is_loaded = True
        self.active_provider = "MockCPU"
        rng = np.random.default_rng(123)
        v = rng.normal(size=(512,)).astype(np.float32)
        self._vec = v / np.linalg.norm(v)

    def warmup(self):
        return True

    def detect_faces(self, frame, det_threshold=None):
        h, w = frame.shape[:2]
        bbox = np.array([w // 4, h // 4, (3 * w) // 4, (3 * h) // 4], dtype=int)
        raw_bbox = bbox.astype(np.float32)
        kps = np.array([
            [w * 0.40, h * 0.40],
            [w * 0.60, h * 0.40],
            [w * 0.50, h * 0.52],
            [w * 0.42, h * 0.65],
            [w * 0.58, h * 0.65],
        ], dtype=np.float32)
        crop = frame[bbox[1]:bbox[3], bbox[0]:bbox[2]].copy()
        return [
            FaceResult(
                bbox=bbox,
                raw_bbox=raw_bbox,
                score=0.95,
                crop=crop,
                is_quality=True,
                is_frontal=True,
                quality_score=0.92,
                sharpness=150.0,
                kps=kps,
                embedding=None,
            )
        ]

    def extract_embedding(self, frame, face_res):
        face_res.embedding = self._vec.copy()
        return face_res.embedding

    def get_faces(self, frame, extract_embeddings=True, det_threshold=None):
        faces = self.detect_faces(frame, det_threshold=det_threshold)
        if extract_embeddings:
            for f in faces:
                self.extract_embedding(frame, f)
        return faces


class ApiIntegrationTests(unittest.TestCase):
    def _make_jpeg_bytes(self) -> bytes:
        img = np.full((160, 160, 3), 120, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return buf.tobytes()

    def _make_video_bytes(self, tmpdir: str) -> bytes:
        path = f"{tmpdir}/sample.avi"
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 160))
        for i in range(6):
            frame = np.full((160, 160, 3), 80 + i * 10, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        with open(path, "rb") as f:
            return f.read()

    def test_full_face_rag_and_detection_flow(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            pipeline = FaceRecognitionPipeline(
                embedder=_MockEmbedder(),
                rag_store=store,
                liveness=FaceLivenessDetector(enabled=False),
                quality_assessor=FaceQualityAssessor(enabled=False),
            )
            app = create_app(pipeline=pipeline)
            client = TestClient(app)

            # 1. Health check
            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["status"], "ok")

            # 2. Enroll identity via image
            jpg = self._make_jpeg_bytes()
            r_enroll = client.post(
                "/api/identities/enroll",
                files={"file": ("face.jpg", jpg, "image/jpeg")},
                data={"label": "Subhankar", "role": "CSE"},
            )
            self.assertEqual(r_enroll.status_code, 200)
            pid = r_enroll.json()["person_id"]

            # 3. Single-image detection + FAISS RAG retrieval
            r_det = client.post(
                "/api/detect/image",
                files={"file": ("query.jpg", jpg, "image/jpeg")},
            )
            self.assertEqual(r_det.status_code, 200)
            det_data = r_det.json()
            self.assertEqual(det_data["face_count"], 1)
            self.assertEqual(det_data["detections"][0]["status"], "recognised")
            self.assertEqual(det_data["detections"][0]["person_id"], pid)
            self.assertEqual(det_data["detections"][0]["rag_matches"][0]["label"], "Subhankar")

            # 4. Upload video and stream MJPEG frames
            vid_bytes = self._make_video_bytes(tmpdir)
            r_up = client.post(
                "/api/videos/upload",
                files={"file": ("clip.avi", vid_bytes, "video/x-msvideo")},
            )
            self.assertEqual(r_up.status_code, 200)
            video_id = r_up.json()["video_id"]

            r_stream = client.get(f"/api/videos/{video_id}/stream")
            self.assertEqual(r_stream.status_code, 200)
            self.assertIn(b"--frame", r_stream.content)

            # 5. Browser webcam WebSocket detection (recognition runs every 3rd frame; 3 votes -> 7 frames)
            with client.websocket_connect("/ws/detect/test_ws") as ws:
                for _ in range(7):
                    ws.send_bytes(jpg)
                    msg = ws.receive_json()
                    self.assertEqual(len(msg["detections"]), 1)
                self.assertEqual(msg["detections"][0]["status"], "recognised")
                self.assertEqual(msg["detections"][0]["label"], "Subhankar")

            # 6. Research endpoint check
            r_res = client.get("/api/research/latest")
            self.assertEqual(r_res.status_code, 200)
            self.assertIn("available", r_res.json())

            # 7. Rename & delete identity
            r_patch = client.patch(f"/api/identities/{pid}", json={"label": "Subhankar Das"})
            self.assertEqual(r_patch.status_code, 200)
            r_del = client.delete(f"/api/identities/{pid}")
            self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
