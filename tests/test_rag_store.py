"""Unit tests for the local FAISS Vector RAG store."""

import tempfile
import unittest
import numpy as np

from face_engine.rag_store import FaceRAGStore


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,)).astype(np.float32)
    return v / np.linalg.norm(v)


class FaceRAGStoreTests(unittest.TestCase):
    def test_enroll_search_persist_and_delete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            emb_a = _unit(1)
            emb_b = _unit(2)
            crop = np.full((64, 64, 3), 180, dtype=np.uint8)

            pid_a = store.add_identity(emb_a.reshape(1, -1), label="Alice", face_crops=[crop], role="Student")
            pid_b = store.add_identity(emb_b.reshape(1, -1), label="Bob", face_crops=[crop])

            self.assertEqual(store.get_stats()["total_identities"], 2)
            self.assertEqual(store.get_stats()["faiss_vectors"], 2)

            # Cosine search retrieves Alice first with ~1.0 similarity
            hits = store.rag_retrieve(emb_a, top_k=2)
            self.assertEqual(hits[0]["person_id"], pid_a)
            self.assertEqual(hits[0]["label"], "Alice")
            self.assertEqual(hits[0]["role"], "Student")
            self.assertGreater(hits[0]["similarity"], 0.99)

            # Persistence across reload
            reloaded = FaceRAGStore(data_dir=tmpdir)
            self.assertEqual(reloaded.get_stats()["total_identities"], 2)
            hits2 = reloaded.search(emb_b, top_k=1)
            self.assertEqual(hits2[0][0], pid_b)

            # Rename & delete
            self.assertTrue(reloaded.rename_identity(pid_a, "Alice Cooper"))
            self.assertEqual(reloaded.get_identity(pid_a)["label"], "Alice Cooper")
            self.assertTrue(reloaded.delete_identity(pid_a))
            self.assertEqual(reloaded.get_stats()["total_identities"], 1)

    def test_pending_queue_approve_and_reject(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir)
            emb = _unit(7)
            crop = np.full((48, 48, 3), 90, dtype=np.uint8)

            req_id = store.add_pending(emb.reshape(1, -1), [crop])
            matches = store.search_pending(emb, threshold=0.9)
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0][0], req_id)

            pid = store.approve_pending(req_id, label="Charlie", role="Visitor")
            self.assertIsNotNone(pid)
            self.assertEqual(len(store.list_pending()), 0)
            self.assertEqual(store.get_identity(pid)["label"], "Charlie")


if __name__ == "__main__":
    unittest.main()
