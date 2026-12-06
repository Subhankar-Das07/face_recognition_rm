"""Unit tests for FIQA quality assessment, pre-norm L2 magnitude, and weighted centroids."""

import os
import unittest
import cv2
import numpy as np

from face_engine.config import MODELS_CACHE_DIR
from face_engine.quality import FaceQualityAssessor
from face_engine.rag_store import FaceRAGStore


class QualityFiqaTests(unittest.TestCase):
    def test_ediffiqa_onnx_inference_sharp_vs_blurred(self):
        model_path = os.path.join(MODELS_CACHE_DIR, "fiqa", "ediffiqa_t.onnx")
        if not os.path.exists(model_path):
            self.skipTest("ediffiqa_t.onnx not downloaded")

        qa = FaceQualityAssessor(model_path=model_path, enabled=True)
        self.assertTrue(qa.warmup())

        # Use real aligned crop if actor.png is available, else structured pattern
        actor = "/home/bo/.gemini/antigravity/brain/8ef2d4e1-775e-4079-8ed4-39146444cae3/scratch/camera_Intelligence/marketing/instagram-reel/assets/actor.png"
        if os.path.exists(actor):
            from face_engine.embedder import FaceEmbedder
            emb = FaceEmbedder()
            faces = emb.get_faces(cv2.imread(actor), extract_embeddings=True)
            self.assertTrue(len(faces) >= 1)
            aligned = faces[0].aligned_crop
            self.assertGreater(faces[0].embedding_norm, 5.0)
        else:
            aligned = np.zeros((112, 112, 3), dtype=np.uint8)
            cv2.circle(aligned, (56, 56), 30, (220, 200, 180), -1)

        blurred = cv2.GaussianBlur(aligned, (25, 25), 6.0)
        q_clean, _ = qa.score_fiqa(aligned)
        q_blur, _ = qa.score_fiqa(blurred)
        self.assertIsNotNone(q_clean)
        self.assertIsNotNone(q_blur)
        self.assertGreater(q_clean, q_blur)

        tel = qa.assess(
            pose_ok=True,
            laplacian_var=120.0,
            heuristic_quality=0.85,
            aligned_crop=aligned,
            embedding_norm=20.0,
        )
        d = tel.to_dict()
        self.assertIn("pose_ok", d)
        self.assertIn("laplacian_var", d)
        self.assertIn("embedding_norm", d)
        self.assertIn("fiqa_score", d)
        self.assertIn("combined_quality", d)

    def test_quality_weighted_centroid_math(self):
        e_high = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        e_low = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        mat = np.stack([e_high, e_low], axis=0)
        weights = np.array([0.95, 0.05], dtype=np.float32)

        weighted = FaceRAGStore.compute_prototype(mat, weights=weights, weighted=True)
        unweighted = FaceRAGStore.compute_prototype(mat, weights=None, weighted=False)

        self.assertAlmostEqual(float(np.linalg.norm(weighted)), 1.0, places=5)
        # Weighted prototype must lean much closer to high-quality sample e_high
        self.assertGreater(float(np.dot(weighted, e_high)), float(np.dot(unweighted, e_high)))


if __name__ == "__main__":
    unittest.main()
