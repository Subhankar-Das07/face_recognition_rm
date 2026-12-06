"""
exp_fiqa_edc.py — Experiment 2: Face Quality Assessment (FIQA) Ablation via EDC Curves.

Computes Error-vs-Discard Characteristic (EDC) curves (FNMR vs. fraction of lowest-quality
samples discarded from 0% to 50%) comparing:
    - Random discard baseline
    - Classical Laplacian Blur Variance
    - Pre-Norm Embedding L2 Magnitude (||e||_2)
    - Learned Neural FIQA (eDifFIQA-T)
Quantifies partial Area Under EDC (pAUC) over [0%, 50%].
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from face_engine.embedder import FaceEmbedder, compute_sharpness
from face_engine.quality import FaceQualityAssessor
from research.dataset_utils import FaceSample, apply_degradation_112


def _edc_curve(errors: np.ndarray, qualities: np.ndarray, discard_fracs: np.ndarray) -> np.ndarray:
    """Compute FNMR at each discard fraction by removing lowest-quality samples."""
    order = np.argsort(qualities)  # lowest quality first
    n = len(errors)
    fnmr_vals = []
    for frac in discard_fracs:
        k_drop = int(round(frac * n))
        kept = order[k_drop:]
        if kept.size == 0:
            fnmr_vals.append(0.0)
        else:
            fnmr_vals.append(float(np.mean(errors[kept])))
    return np.array(fnmr_vals, dtype=np.float32)


def run_fiqa_edc_ablation(
    embedder: FaceEmbedder,
    quality_assessor: FaceQualityAssessor,
    dataset: Dict[str, List[FaceSample]],
    results_dir: str,
    backbone: str = "arcface_r50",
    similarity_threshold: float = 0.40,
) -> dict:
    """Run Experiment 2 on mixed clean + degraded genuine probe pairs."""
    os.makedirs(results_dir, exist_ok=True)
    persons = sorted(dataset.keys())

    # Enrollment: clean sample 0 per person
    gallery_embs = {
        p: embedder.extract_embedding_from_aligned(dataset[p][0].aligned_112, backbone=backbone)
        for p in persons
    }

    probe_errors = []
    q_lap = []
    q_norm = []
    q_fiqa = []

    conditions = ("clean", "low_res_32", "blur_sigma2", "blur_sigma4", "low_light")
    for p in persons:
        gal = gallery_embs[p]
        for s_idx, s in enumerate(dataset[p][1:], start=1):
            # Evaluate each probe across clean and a deterministic degradation mix
            cond = conditions[s_idx % len(conditions)]
            crop = s.aligned_112 if cond == "clean" else apply_degradation_112(s.aligned_112, cond, seed=100 + s_idx)

            # Extract raw pre-norm embedding to measure ||e||_2 directly
            sess, in_name, out_names, color_order, _ = embedder._ensure_backbone_loaded(backbone)
            import cv2
            swap_rb = (color_order == "RGB")
            blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=swap_rb)
            raw_vec = sess.run(out_names, {in_name: blob})[0].reshape(-1).astype(np.float32)
            raw_norm = float(np.linalg.norm(raw_vec))
            emb = raw_vec / raw_norm if raw_norm > 0 else raw_vec

            sim = float(np.dot(emb, gal))
            is_fnm = 1.0 if sim < similarity_threshold else 0.0
            probe_errors.append(is_fnm)

            q_lap.append(compute_sharpness(crop))
            q_norm.append(raw_norm)
            fiqa_val, _ = quality_assessor.score_fiqa(crop)
            q_fiqa.append(fiqa_val if fiqa_val is not None else 0.0)

    errors_arr = np.array(probe_errors, dtype=np.float32)
    discard_fracs = np.linspace(0.0, 0.50, 11)

    rng = np.random.default_rng(7)
    rand_scores = rng.random(len(errors_arr))

    curves = {
        "random": _edc_curve(errors_arr, rand_scores, discard_fracs),
        "laplacian_blur": _edc_curve(errors_arr, np.array(q_lap, dtype=np.float32), discard_fracs),
        "embedding_l2_norm": _edc_curve(errors_arr, np.array(q_norm, dtype=np.float32), discard_fracs),
    }
    if quality_assessor.is_available:
        curves["ediffiqa_t"] = _edc_curve(errors_arr, np.array(q_fiqa, dtype=np.float32), discard_fracs)

    pauc_summary = {}
    for name, ys in curves.items():
        area = float(np.trapezoid(ys, discard_fracs))
        pauc_summary[name] = {
            "pauc_0_50": round(area, 5),
            "fnmr_at_0pct": round(float(ys[0]), 4),
            "fnmr_at_30pct": round(float(ys[6]), 4),
            "fnmr_at_50pct": round(float(ys[-1]), 4),
        }

    # Plot EDC curves
    edc_path = os.path.join(results_dir, "exp2_fiqa_edc.png")
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=160)
    styles = {
        "random": ("#94a3b8", "--"),
        "laplacian_blur": ("#f59e0b", "-."),
        "embedding_l2_norm": ("#3b82f6", "-"),
        "ediffiqa_t": ("#22c55e", "-"),
    }
    for name, ys in curves.items():
        c, ls = styles.get(name, ("#e2e8f0", "-"))
        ax.plot(
            discard_fracs * 100.0,
            ys * 100.0,
            linestyle=ls,
            color=c,
            lw=2.2,
            marker="o",
            markersize=4,
            label=f"{name} (pAUC={pauc_summary[name]['pauc_0_50']:.4f})",
        )
    ax.set_title("Experiment 2: Error-vs-Discard Characteristic (EDC) Curves")
    ax.set_xlabel("Fraction of Lowest-Quality Samples Discarded (%)")
    ax.set_ylabel("False Non-Match Rate — FNMR (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(edc_path)
    plt.close(fig)

    return {
        "n_probes": int(len(errors_arr)),
        "threshold": similarity_threshold,
        "methods": pauc_summary,
        "plots": {"edc": "exp2_fiqa_edc.png"},
    }
