"""Unit tests for 5-point anatomical face quality and pose gates."""

import unittest
import numpy as np

from face_engine.embedder import compute_face_quality, compute_sharpness, is_frontal_face


class FaceQualityGatesTests(unittest.TestCase):
    def test_frontal_landmarks_pass(self):
        bbox = np.array([50, 50, 150, 150])
        kps = np.array([
            [80.0, 80.0],    # left eye
            [120.0, 80.0],   # right eye
            [100.0, 105.0],  # nose
            [85.0, 130.0],   # left mouth
            [115.0, 130.0],  # right mouth
        ])
        self.assertTrue(is_frontal_face(kps, bbox))

    def test_extreme_side_profile_rejected(self):
        bbox = np.array([50, 50, 150, 150])
        kps = np.array([
            [110.0, 80.0],
            [122.0, 80.0],
            [128.0, 105.0],  # nose outside eye span
            [115.0, 130.0],
            [125.0, 130.0],
        ])
        self.assertFalse(is_frontal_face(kps, bbox))

    def test_downward_pitch_rejected(self):
        bbox = np.array([50, 50, 150, 150])
        kps = np.array([
            [80.0, 100.0],
            [120.0, 100.0],
            [100.0, 95.0],   # nose above eyes
            [90.0, 115.0],
            [110.0, 115.0],
        ])
        self.assertFalse(is_frontal_face(kps, bbox))

    def test_inverted_non_face_landmarks_rejected(self):
        bbox = np.array([50, 50, 150, 150])
        kps = np.array([
            [80.0, 130.0],   # eyes below mouth
            [120.0, 130.0],
            [100.0, 100.0],
            [85.0, 70.0],
            [115.0, 70.0],
        ])
        self.assertFalse(is_frontal_face(kps, bbox))

    def test_bad_aspect_ratio_rejected(self):
        bbox = np.array([0, 0, 200, 80])  # ar = 2.5
        kps = np.array([
            [60.0, 25.0],
            [140.0, 25.0],
            [100.0, 45.0],
            [70.0, 65.0],
            [130.0, 65.0],
        ])
        self.assertFalse(is_frontal_face(kps, bbox))

    def test_none_or_empty_kps_rejected(self):
        self.assertFalse(is_frontal_face(None))
        self.assertFalse(is_frontal_face([]))

    def test_sharpness_and_quality_score(self):
        flat = np.full((80, 80, 3), 128, dtype=np.uint8)
        self.assertEqual(compute_sharpness(flat), 0.0)

        textured = np.zeros((96, 96, 3), dtype=np.uint8)
        textured[::2, ::2] = 255
        self.assertGreater(compute_sharpness(textured), 100.0)

        bbox = np.array([0, 0, 96, 96])
        kps = np.array([[30, 30], [66, 30], [48, 52], [34, 74], [62, 74]], dtype=float)
        q = compute_face_quality(textured, 0.9, kps, bbox)
        self.assertGreater(q, 0.7)


if __name__ == "__main__":
    unittest.main()
