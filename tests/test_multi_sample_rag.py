"""Unit tests for multi-sample enrollment, weighted prototypes, and backbone namespaces."""

import tempfile
import unittest
import numpy as np

from face_engine.rag_store import FaceRAGStore


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(512,)).astype(np.float32)
    return v / np.linalg.norm(v)


class MultiSampleRAGTests(unittest.TestCase):
    def test_multi_sample_append_updates_prototype_and_retrieval_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir, retrieval_mode="quality_weighted_centroid")
            e1 = _unit_vec(1)
            e2 = _unit_vec(2)
            crop = np.full((40, 40, 3), 150, dtype=np.uint8)

            pid = store.add_identity(
                e1.reshape(1, -1),
                label="MultiSample",
                face_crops=[crop],
                quality_weights=np.array([0.9], dtype=np.float32),
            )
            proto_before = store.get_prototype(pid)

            ok = store.append_embeddings(
                pid,
                e2.reshape(1, -1),
                face_crops=[crop],
                quality_weights=np.array([0.8], dtype=np.float32),
            )
            self.assertTrue(ok)
            meta = store.get_identity(pid)
            self.assertEqual(meta["sample_count"], 2)

            proto_after = store.get_prototype(pid)
            self.assertFalse(np.allclose(proto_before, proto_after))

            # Switch retrieval modes cleanly
            store.set_retrieval_mode("exemplar_max")
            self.assertEqual(store.get_stats()["faiss_vectors"], 2)
            store.set_retrieval_mode("mean_centroid")
            self.assertEqual(store.get_stats()["faiss_vectors"], 1)

    def test_backbone_namespaces_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            s_arc = FaceRAGStore.for_backbone(tmpdir, "arcface_r50")
            s_ada = FaceRAGStore.for_backbone(tmpdir, "adaface_ir50")

            s_arc.add_identity(_unit_vec(11).reshape(1, -1), label="ArcOnly")
            self.assertEqual(s_arc.get_stats()["total_identities"], 1)
            self.assertEqual(s_ada.get_stats()["total_identities"], 0)


if __name__ == "__main__":
    unittest.main()
