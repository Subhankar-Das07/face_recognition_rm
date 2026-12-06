"""Unit tests for MiniFASNetV2 ONNX anti-spoofing and pipeline SPOOF gating."""

import os
import tempfile
import unittest
import cv2
import numpy as np

from face_engine.config import MODELS_CACHE_DIR
from face_engine.embedder import FaceResult
from face_engine.liveness import FaceLivenessDetector, LivenessResult, crop_for_liveness
from face_engine.pipeline import FaceRecognitionPipeline
from face_engine.rag_store import FaceRAGStore


class _StubEmbedder:
    is_loaded = True
    active_provider = "StubCPU"
    recognition_backbone = "arcface_r50"

    def detect_faces(self, frame, det_threshold=None):
        h, w = frame.shape[:2]
        bbox = np.array([20, 20, w - 20, h - 20], dtype=int)
        kps = np.array([[50, 50], [110, 50], [80, 80], [55, 110], [105, 110]], dtype=np.float32)
        return [
            FaceResult(
                bbox=bbox,
                raw_bbox=bbox.astype(np.float32),
                score=0.95,
                crop=frame[20:h - 20, 20:w - 20].copy(),
                is_quality=True,
                is_frontal=True,
                quality_score=0.9,
                sharpness=120.0,
                kps=kps,
            )
        ]

    def extract_embedding(self, frame, face_res):
        v = np.ones((512,), dtype=np.float32)
        v /= np.linalg.norm(v)
        face_res.embedding = v
        face_res.embedding_norm = 20.0
        return v


class _AlwaysSpoofLiveness:
    is_available = True
    is_loaded = True

    def warmup(self):
        return True

    def check(self, frame, bbox, threshold=0.5, enabled=True):
        return LivenessResult(
            enabled=True,
            is_live=False,
            live_score=0.05,
            spoof_print_score=0.80,
            spoof_replay_score=0.15,
            status="SPOOF",
        )


class LivenessTests(unittest.TestCase):
    def test_crop_for_liveness_scale_and_shape(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        bbox = np.array([100, 60, 180, 160])
        crop = crop_for_liveness(img, bbox, scale=2.7, out_w=80, out_h=80)
        self.assertEqual(crop.shape, (80, 80, 3))

    def test_onnx_graph_and_real_inference_when_present(self):
        model_path = os.path.join(MODELS_CACHE_DIR, "liveness", "MiniFASNetV2.onnx")
        if not os.path.exists(model_path):
            self.skipTest("MiniFASNetV2.onnx not downloaded")

        det = FaceLivenessDetector(model_path=model_path, enabled=True)
        self.assertTrue(det.warmup())
        self.assertEqual(det._in_hw, (80, 80))
        self.assertEqual(det._num_classes, 3)

        actor = "/home/bo/.gemini/antigravity/brain/8ef2d4e1-775e-4079-8ed4-39146444cae3/scratch/camera_Intelligence/marketing/instagram-reel/assets/actor.png"
        if os.path.exists(actor):
            frame = cv2.imread(actor)
            res = det.check(frame, np.array([150, 80, 350, 320]))
            self.assertTrue(res.enabled)
            self.assertIn(res.status, ("LIVE", "SPOOF"))
            self.assertAlmostEqual(
                res.live_score + res.spoof_print_score + res.spoof_replay_score,
                1.0,
                places=2,
            )

    def test_pipeline_blocks_spoof_from_rag_match_and_pending(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            emb = np.ones((512,), dtype=np.float32)
            emb /= np.linalg.norm(emb)
            store.add_identity(emb.reshape(1, -1), label="EnrolledPerson")

            pipe = FaceRecognitionPipeline(
                embedder=_StubEmbedder(),
                rag_store=store,
                liveness=_AlwaysSpoofLiveness(),
            )
            frame = np.full((160, 160, 3), 120, dtype=np.uint8)
            _, dets, _ = pipe.process_frame(frame, session_id="spoof_sess", config={"enable_liveness": True})
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0]["status"], "spoof")
            self.assertEqual(dets[0]["liveness"]["status"], "SPOOF")
            self.assertIsNone(dets[0]["person_id"])
            self.assertEqual(len(store.list_pending()), 0)


if __name__ == "__main__":
    unittest.main()
