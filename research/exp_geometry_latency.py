"""
exp_geometry_latency.py — Experiment 5: Embedding Geometry & Per-Stage Latency Profiler.

1. Projects 512-d embeddings into 2D via t-SNE (and PCA fallback), computing
   Silhouette Score, mean intra-class cosine similarity, and mean nearest-impostor margin.
2. Measures real per-stage wall-clock latency (Mean, P50, P95 ms & end-to-end FPS)
   on the current hardware for SCRFD, ByteTrack, 5-pt Align, FIQA, MiniFASNetV2,
   ArcFace/AdaFace, and FAISS Search.
"""

from __future__ import annotations

import os
import tempfile
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from face_engine.embedder import FaceEmbedder, align_face_112
from face_engine.liveness import FaceLivenessDetector
from face_engine.ort_utils import detect_physical_cores
from face_engine.quality import FaceQualityAssessor
from face_engine.rag_store import FaceRAGStore
from face_engine.tracker import FaceTracker
from research.dataset_utils import FaceSample


def _lat_stats(samples_ms: List[float]) -> dict:
    if not samples_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.array(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def run_geometry_and_latency(
    embedder: FaceEmbedder,
    liveness: FaceLivenessDetector,
    quality_assessor: FaceQualityAssessor,
    dataset: Dict[str, List[FaceSample]],
    results_dir: str,
    backbone: str = "arcface_r50",
    n_iters: int = 20,
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    persons = sorted(dataset.keys())

    # ── Part A: Embedding Geometry ────────────────────────────────────────────
    all_vecs = []
    all_labels = []
    per_person_vecs: Dict[str, List[np.ndarray]] = {}

    for p_idx, p in enumerate(persons):
        vecs = []
        for s in dataset[p]:
            v = embedder.extract_embedding_from_aligned(s.aligned_112, backbone=backbone)
            all_vecs.append(v)
            all_labels.append(p_idx)
            vecs.append(v)
        per_person_vecs[p] = vecs

    emb_mat = np.stack(all_vecs, axis=0)
    labels_arr = np.array(all_labels, dtype=np.int32)

    sil = float(silhouette_score(emb_mat, labels_arr, metric="cosine")) if len(persons) >= 2 and len(emb_mat) > len(persons) else 0.0

    # Intra-class cosine similarity & nearest-impostor margin
    intra_sims = []
    nearest_imp_margins = []
    centroids = {p: np.mean(np.stack(vs, axis=0), axis=0) for p, vs in per_person_vecs.items()}
    for p in centroids:
        c = centroids[p]
        centroids[p] = c / max(1e-8, float(np.linalg.norm(c)))

    for p in persons:
        vs = np.stack(per_person_vecs[p], axis=0)
        sim_self = vs @ vs.T
        if vs.shape[0] > 1:
            tri = sim_self[np.triu_indices(vs.shape[0], k=1)]
            intra_sims.extend(tri.tolist())
        other_cents = [centroids[op] for op in persons if op != p]
        if other_cents:
            other_mat = np.stack(other_cents, axis=0)
            for v in vs:
                gen_sim = float(np.dot(v, centroids[p]))
                max_imp = float(np.max(other_mat @ v))
                nearest_imp_margins.append(gen_sim - max_imp)

    # 2D projection (t-SNE when N >= 10, else PCA)
    if len(emb_mat) >= 10:
        perp = max(2, min(15, (len(emb_mat) - 1) // 3))
        coords = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(emb_mat)
        proj_name = "t-SNE"
    else:
        coords = PCA(n_components=2, random_state=42).fit_transform(emb_mat)
        proj_name = "PCA"

    tsne_path = os.path.join(results_dir, "exp5_tsne_clusters.png")
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=160)
    cmap = plt.get_cmap("tab10")
    for p_idx, p in enumerate(persons):
        mask = labels_arr == p_idx
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=48,
            alpha=0.85,
            color=cmap(p_idx % 10),
            label=p.replace("_", " "),
        )
    ax.set_title(f"Experiment 5: 512-d {backbone} {proj_name} Clusters (Silhouette={sil:.3f})")
    ax.set_xlabel(f"{proj_name} Dim 1")
    ax.set_ylabel(f"{proj_name} Dim 2")
    ax.legend(fontsize=7.5, ncol=2, loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(tsne_path)
    plt.close(fig)

    # ── Part B: Real Per-Stage Latency Profiler ───────────────────────────────
    sample = dataset[persons[0]][0]
    probe_img = sample.image_bgr
    probe_bbox = sample.bbox
    probe_kps = sample.kps

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FaceRAGStore(data_dir=tmpdir, backbone=backbone)
        for p in persons:
            store.add_identity(np.stack(per_person_vecs[p][:2], axis=0), label=p)

        tracker = FaceTracker(frame_rate=30)
        # Warm-up 2 iterations before timing
        for _ in range(2):
            faces = embedder.detect_faces(probe_img, det_threshold=0.35)
            tracker.update(faces)
            if faces:
                align_face_112(probe_img, faces[0].kps)
                embedder.extract_embedding_from_aligned(sample.aligned_112, backbone=backbone)
                quality_assessor.score_fiqa(sample.aligned_112)
                liveness.check(probe_img, probe_bbox, enabled=True)
                store.search(per_person_vecs[persons[0]][0], top_k=5)

        t_det, t_trk, t_aln, t_fiqa, t_live, t_rec, t_faiss = [], [], [], [], [], [], []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            faces = embedder.detect_faces(probe_img, det_threshold=0.35)
            t1 = time.perf_counter()
            tracker.update(faces)
            t2 = time.perf_counter()
            aligned = align_face_112(probe_img, probe_kps)
            t3 = time.perf_counter()
            quality_assessor.score_fiqa(aligned)
            t4 = time.perf_counter()
            liveness.check(probe_img, probe_bbox, enabled=True)
            t5 = time.perf_counter()
            emb = embedder.extract_embedding_from_aligned(aligned, backbone=backbone)
            t6 = time.perf_counter()
            store.search(emb, top_k=5)
            t7 = time.perf_counter()

            t_det.append((t1 - t0) * 1000.0)
            t_trk.append((t2 - t1) * 1000.0)
            t_aln.append((t3 - t2) * 1000.0)
            t_fiqa.append((t4 - t3) * 1000.0)
            t_live.append((t5 - t4) * 1000.0)
            t_rec.append((t6 - t5) * 1000.0)
            t_faiss.append((t7 - t6) * 1000.0)

    stages = {
        "SCRFD Detection": _lat_stats(t_det),
        "ByteTrack": _lat_stats(t_trk),
        "5-Pt Align": _lat_stats(t_aln),
        "FIQA (eDifFIQA-T)": _lat_stats(t_fiqa),
        "MiniFASNetV2": _lat_stats(t_live),
        f"Backbone ({backbone})": _lat_stats(t_rec),
        "FAISS Search": _lat_stats(t_faiss),
    }
    full_uncommitted_ms = sum(v["mean_ms"] for v in stages.values())
    steady_tracked_ms = stages["SCRFD Detection"]["mean_ms"] + stages["ByteTrack"]["mean_ms"]

    lat_path = os.path.join(results_dir, "exp5_latency_breakdown.png")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    names = list(stages.keys())
    means = [stages[n]["mean_ms"] for n in names]
    p95s = [stages[n]["p95_ms"] for n in names]
    y = np.arange(len(names))
    ax.barh(y - 0.18, means, height=0.35, label="Mean (ms)", color="#3b82f6")
    ax.barh(y + 0.18, p95s, height=0.35, label="P95 (ms)", color="#f59e0b")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Latency (ms)")
    ax.set_title(
        f"Experiment 5: Per-Stage Latency ({embedder.active_provider}, {detect_physical_cores()} cores) | "
        f"Tracked FPS: {1000.0 / max(1.0, steady_tracked_ms):.1f}"
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(lat_path)
    plt.close(fig)

    return {
        "geometry": {
            "backbone": backbone,
            "projection": proj_name,
            "n_samples": int(len(emb_mat)),
            "n_identities": len(persons),
            "silhouette_score": round(sil, 4),
            "mean_intra_class_cosine": round(float(np.mean(intra_sims)) if intra_sims else 0.0, 4),
            "mean_impostor_margin": round(float(np.mean(nearest_imp_margins)) if nearest_imp_margins else 0.0, 4),
        },
        "latency": {
            "provider": embedder.active_provider,
            "physical_cores": detect_physical_cores(),
            "image_shape": list(probe_img.shape),
            "stages": stages,
            "uncommitted_frame_ms": round(full_uncommitted_ms, 2),
            "uncommitted_fps": round(1000.0 / max(0.1, full_uncommitted_ms), 2),
            "steady_tracked_frame_ms": round(steady_tracked_ms, 2),
            "steady_tracked_fps": round(1000.0 / max(0.1, steady_tracked_ms), 2),
        },
        "plots": {
            "tsne": "exp5_tsne_clusters.png",
            "latency": "exp5_latency_breakdown.png",
        },
    }
