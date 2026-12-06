"""
exp_rag_consensus.py — Experiment 3: Multi-Sample Prototype & Temporal Consensus Ablation.

Evaluates:
    A) 1-shot vs 3-shot vs 5-shot enrollment across retrieval modes:
       (exemplar_max, mean_centroid, quality_weighted_centroid)
    B) Temporal consensus CONSENSUS_MIN_VOTES = 1, 3, 5 measuring FAR, Time-to-Lock, and ID flips.
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from face_engine.embedder import FaceEmbedder
from face_engine.quality import FaceQualityAssessor
from face_engine.rag_store import FaceRAGStore
from face_engine.recognizer import FaceRecognizer
from research.dataset_utils import FaceSample, apply_degradation_112


class _SimTracker:
    def __init__(self):
        self.buffers = {}
        self.identified = set()

    def add(self, track_id, emb, crop, w=1.0):
        self.buffers.setdefault(track_id, []).append((emb, crop, w))

    def get_candidate_buffer_len(self, track_id):
        return len(self.buffers.get(track_id, []))

    def get_candidate_embeddings(self, track_id, min_samples=4):
        buf = self.buffers.get(track_id, [])
        if len(buf) < min_samples:
            return None
        return (
            np.stack([x[0] for x in buf], axis=0),
            [x[1] for x in buf],
            np.array([x[2] for x in buf], dtype=np.float32),
        )

    def clear_candidate_buffer(self, track_id):
        self.buffers.pop(track_id, None)

    def mark_identified(self, track_id):
        self.identified.add(track_id)

    def is_identified(self, track_id):
        return track_id in self.identified


def run_rag_consensus_ablation(
    embedder: FaceEmbedder,
    quality_assessor: FaceQualityAssessor,
    dataset: Dict[str, List[FaceSample]],
    results_dir: str,
    backbone: str = "arcface_r50",
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    persons = [p for p in sorted(dataset.keys()) if len(dataset[p]) >= 6]
    if len(persons) < 3:
        persons = sorted(dataset.keys())

    # Precompute clean + degraded probe embeddings + FIQA quality weights
    embs_clean: Dict[str, List[np.ndarray]] = {}
    quals_clean: Dict[str, List[float]] = {}
    for p in persons:
        e_list, q_list = [], []
        for idx, s in enumerate(dataset[p]):
            # Inject 1 low-quality blurry sample into shot pool to test quality weighting!
            if idx == 1:
                crop = apply_degradation_112(s.aligned_112, "blur_sigma4", seed=idx)
            else:
                crop = s.aligned_112
            emb = embedder.extract_embedding_from_aligned(crop, backbone=backbone)
            fiqa, _ = quality_assessor.score_fiqa(crop)
            q = fiqa if fiqa is not None else float(min(1.0, s.laplacian_var / 150.0))
            e_list.append(emb)
            q_list.append(max(0.05, float(q)))
        embs_clean[p] = e_list
        quals_clean[p] = q_list

    shots = [1, 3, 5]
    modes = ("exemplar_max", "mean_centroid", "quality_weighted_centroid")
    rag_ablation: Dict[str, dict] = {}

    for k_shot in shots:
        shot_key = f"{k_shot}-shot"
        rag_ablation[shot_key] = {}
        for mode in modes:
            with tempfile.TemporaryDirectory() as tmpdir:
                store = FaceRAGStore(data_dir=tmpdir, backbone=backbone, retrieval_mode=mode)
                pid_map = {}
                for p in persons:
                    n_enroll = min(k_shot, max(1, len(embs_clean[p]) - 1))
                    mat = np.stack(embs_clean[p][:n_enroll], axis=0)
                    wts = np.array(quals_clean[p][:n_enroll], dtype=np.float32)
                    pid = store.add_identity(mat, label=p, quality_weights=wts)
                    pid_map[p] = pid

                correct = 0
                total = 0
                margins = []
                for p in persons:
                    start_probe = min(k_shot, max(1, len(embs_clean[p]) - 1))
                    for q_emb in embs_clean[p][start_probe:]:
                        hits = store.search(q_emb, top_k=2)
                        total += 1
                        if hits and hits[0][0] == pid_map[p]:
                            correct += 1
                        if len(hits) >= 2:
                            margins.append(hits[0][2] - hits[1][2])
                rag_ablation[shot_key][mode] = {
                    "rank1": round(correct / max(1, total), 4),
                    "mean_margin": round(float(np.mean(margins)) if margins else 0.0, 4),
                    "n_probes": total,
                }

    # Part B: Temporal Consensus Ablation (CONSENSUS_MIN_VOTES = 1, 3, 5)
    import face_engine.recognizer as rec_mod
    consensus_ablation: Dict[str, dict] = {}
    orig_min_votes = rec_mod.CONSENSUS_MIN_VOTES

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = FaceRAGStore(data_dir=tmpdir, backbone=backbone, retrieval_mode="quality_weighted_centroid")
            enrolled_persons = persons[: max(2, len(persons) - 2)]
            unknown_persons = persons[max(2, len(persons) - 2):]
            for p in enrolled_persons:
                mat = np.stack(embs_clean[p][:2], axis=0)
                wts = np.array(quals_clean[p][:2], dtype=np.float32)
                store.add_identity(mat, label=p, quality_weights=wts)

            for min_votes in (1, 3, 5):
                rec_mod.CONSENSUS_MIN_VOTES = min_votes
                lock_frames = []
                false_accepts = 0
                impostor_frames = 0
                id_flips = 0

                # Test genuine tracks
                for t_idx, p in enumerate(enrolled_persons, start=1):
                    tracker = _SimTracker()
                    rec = FaceRecognizer(store)
                    seq = embs_clean[p][2:] + embs_clean[p][2:]
                    prev_pid = None
                    locked_at = None
                    for f_i, e in enumerate(seq[:8], start=1):
                        tracker.add(t_idx, e, np.zeros((32, 32, 3), dtype=np.uint8))
                        out = rec.classify(t_idx, e, tracker, auto_enroll=False, similarity_threshold=0.35)
                        if out.person_id and prev_pid and out.person_id != prev_pid:
                            id_flips += 1
                        if out.person_id:
                            prev_pid = out.person_id
                            if locked_at is None:
                                locked_at = f_i
                    if locked_at is not None:
                        lock_frames.append(locked_at)

                # Test impostor tracks
                for u_idx, p in enumerate(unknown_persons, start=100):
                    tracker = _SimTracker()
                    rec = FaceRecognizer(store)
                    for e in embs_clean[p][:6]:
                        impostor_frames += 1
                        tracker.add(u_idx, e, np.zeros((32, 32, 3), dtype=np.uint8))
                        out = rec.classify(u_idx, e, tracker, auto_enroll=False, similarity_threshold=0.35)
                        if out.status == "recognised":
                            false_accepts += 1

                consensus_ablation[f"votes_{min_votes}"] = {
                    "min_votes": min_votes,
                    "mean_time_to_lock_frames": round(float(np.mean(lock_frames)) if lock_frames else 0.0, 2),
                    "false_accept_rate": round(false_accepts / max(1, impostor_frames), 4),
                    "id_flips_per_track": round(id_flips / max(1, len(enrolled_persons)), 4),
                }
    finally:
        rec_mod.CONSENSUS_MIN_VOTES = orig_min_votes

    # Plot Experiment 3
    plot_path = os.path.join(results_dir, "exp3_rag_consensus.png")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)

    x = np.arange(len(shots))
    w = 0.25
    for idx, mode in enumerate(modes):
        vals = [rag_ablation[f"{k}-shot"][mode]["rank1"] * 100.0 for k in shots]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=mode)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{k}-shot" for k in shots])
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Rank-1 Accuracy (%)")
    ax1.set_title("Multi-Sample Retrieval Modes")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    v_keys = ["votes_1", "votes_3", "votes_5"]
    locks = [consensus_ablation[k]["mean_time_to_lock_frames"] for k in v_keys]
    fars = [consensus_ablation[k]["false_accept_rate"] * 100.0 for k in v_keys]
    ax2.bar(np.arange(3) - 0.16, locks, width=0.32, label="Time-to-Lock (frames)", color="#3b82f6")
    ax2.bar(np.arange(3) + 0.16, fars, width=0.32, label="False Accept Rate (%)", color="#ef4444")
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(["1 Vote", "3 Votes", "5 Votes"])
    ax2.set_title("Temporal Consensus Trade-Off")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    return {
        "shot_retrieval": rag_ablation,
        "temporal_consensus": consensus_ablation,
        "plots": {"rag_consensus": "exp3_rag_consensus.png"},
    }
