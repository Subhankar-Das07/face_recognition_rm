"""Unit tests for temporal consensus recognition and unknown handling."""

import tempfile
import unittest
import numpy as np

from face_engine.rag_store import FaceRAGStore
from face_engine.recognizer import FaceRecognizer


class _StubTracker:
    def __init__(self):
        self.buffers = {}
        self.identified = set()

    def add(self, track_id, emb, crop):
        self.buffers.setdefault(track_id, []).append((emb, crop))

    def get_candidate_buffer_len(self, track_id):
        return len(self.buffers.get(track_id, []))

    def get_candidate_embeddings(self, track_id, min_samples=4):
        buf = self.buffers.get(track_id, [])
        if len(buf) < min_samples:
            return None
        return np.stack([e for e, _ in buf], axis=0), [c for _, c in buf]

    def clear_candidate_buffer(self, track_id):
        self.buffers.pop(track_id, None)

    def mark_identified(self, track_id):
        self.identified.add(track_id)

    def is_identified(self, track_id):
        return track_id in self.identified


def _unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(512,)).astype(np.float32)
    return v / np.linalg.norm(v)


class FaceRecognizerTests(unittest.TestCase):
    def test_temporal_consensus_commits_known_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            emb = _unit(10)
            crop = np.zeros((40, 40, 3), dtype=np.uint8)
            pid = store.add_identity(emb.reshape(1, -1), label="Subhankar", face_crops=[crop])

            tracker = _StubTracker()
            rec = FaceRecognizer(store)

            # 3 frames of matching embeddings satisfy CONSENSUS_MIN_VOTES=3
            res1 = rec.classify(1, emb, tracker)
            self.assertEqual(res1.status, "scanning")
            res2 = rec.classify(1, emb, tracker)
            self.assertEqual(res2.status, "scanning")
            res3 = rec.classify(1, emb, tracker)
            self.assertEqual(res3.status, "recognised")
            self.assertEqual(res3.person_id, pid)
            self.assertEqual(res3.label, "Subhankar")
            self.assertTrue(rec.is_track_committed(1))

    def test_unknown_frontal_face_queues_pending_or_auto_enrolls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            emb_unknown = _unit(99)
            crop = np.zeros((40, 40, 3), dtype=np.uint8)
            tracker = _StubTracker()
            rec = FaceRecognizer(store)

            for _ in range(4):
                tracker.add(5, emb_unknown, crop)
                last = rec.classify(5, emb_unknown, tracker, auto_enroll=False, is_frontal=True)

            self.assertEqual(last.status, "unknown")
            self.assertIsNotNone(last.pending_req_id)
            self.assertEqual(len(store.list_pending()), 1)

            # Track 6 with auto_enroll=True enrolls directly
            emb_auto = _unit(101)
            tracker2 = _StubTracker()
            rec2 = FaceRecognizer(store)
            for _ in range(4):
                tracker2.add(6, emb_auto, crop)
                res_auto = rec2.classify(6, emb_auto, tracker2, auto_enroll=True, is_frontal=True)

            self.assertEqual(res_auto.status, "recognised")
            self.assertEqual(store.get_stats()["total_identities"], 1)


if __name__ == "__main__":
    unittest.main()
