"""
exp_backbones.py — Experiment 1: Backbone & Degradation Robustness Benchmark.

Evaluates available recognition backbones (arcface_r50, arcface_mobile, adaface_ir50)
across clean and degraded domain shifts (low_res_32, blur_sigma2, blur_sigma4,
low_light, occlusion), computing ROC-AUC, EER, TAR@FAR=1e-2 / 1e-3, Rank-1 accuracy,
and generating high-DPI ROC, Rank-1 bar, and score-distribution plots.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from face_engine.embedder import FaceEmbedder
from research.dataset_utils import DEGRADATIONS, FaceSample, apply_degradation_112


def _compute_roc_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) * 0.5)
    opt_thresh = float(thresholds[eer_idx])

    def _tar_at(target_far: float) -> float:
        valid = np.where(fpr <= target_far)[0]
        if valid.size == 0:
            return 0.0
        return float(np.max(tpr[valid]))

    return {
        "auc": round(roc_auc, 4),
        "eer": round(eer, 4),
        "optimal_threshold": round(opt_thresh, 4),
        "tar_at_far_1e2": round(_tar_at(1e-2), 4),
        "tar_at_far_1e3": round(_tar_at(1e-3), 4),
        "fpr": fpr,
        "tpr": tpr,
    }


def run_backbone_benchmark(
    embedder: FaceEmbedder,
    dataset: Dict[str, List[FaceSample]],
    results_dir: str,
) -> dict:
    """Run Experiment 1 across all available backbones and 5+1 domain conditions."""
    os.makedirs(results_dir, exist_ok=True)
    avail = [b["name"] for b in embedder.available_backbones() if b["available"]]
    persons = sorted(dataset.keys())

    # Precompute clean embeddings & degraded embeddings per backbone
    summary: Dict[str, dict] = {}
    roc_plot_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    dist_plot_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for bb in avail:
        clean_embs: Dict[str, List[np.ndarray]] = {}
        for p in persons:
            clean_embs[p] = [
                embedder.extract_embedding_from_aligned(s.aligned_112, backbone=bb)
                for s in dataset[p]
            ]

        bb_metrics: Dict[str, dict] = {}
        for deg in DEGRADATIONS:
            # Gallery = sample 0 (clean) per identity; Probes = samples 1..N under degradation
            gal_vecs = np.stack([clean_embs[p][0] for p in persons], axis=0)
            probe_vecs = []
            probe_labels = []
            for p_idx, p in enumerate(persons):
                for s_idx, s in enumerate(dataset[p][1:], start=1):
                    if deg == "clean":
                        vec = clean_embs[p][s_idx]
                    else:
                        deg_crop = apply_degradation_112(s.aligned_112, deg, seed=42 + s_idx)
                        vec = embedder.extract_embedding_from_aligned(deg_crop, backbone=bb)
                    probe_vecs.append(vec)
                    probe_labels.append(p_idx)

            probe_mat = np.stack(probe_vecs, axis=0)
            sim_mat = probe_mat @ gal_vecs.T  # exact cosine similarity [N_probes, N_persons]

            # Rank-1 identification accuracy
            preds = np.argmax(sim_mat, axis=1)
            rank1 = float(np.mean(preds == np.array(probe_labels)))

            # Pairwise genuine vs impostor scores (probe vs gallery)
            gen_scores = []
            imp_scores = []
            for i, p_idx in enumerate(probe_labels):
                for g_idx in range(len(persons)):
                    sc = float(sim_mat[i, g_idx])
                    if g_idx == p_idx:
                        gen_scores.append(sc)
                    else:
                        imp_scores.append(sc)

            y_true = np.array([1] * len(gen_scores) + [0] * len(imp_scores), dtype=np.int32)
            y_score = np.array(gen_scores + imp_scores, dtype=np.float32)
            roc_res = _compute_roc_metrics(y_true, y_score)

            if deg == "clean":
                roc_plot_data[bb] = (roc_res["fpr"], roc_res["tpr"], roc_res["auc"])
                dist_plot_data[bb] = (np.array(gen_scores), np.array(imp_scores))

            bb_metrics[deg] = {
                "rank1": round(rank1, 4),
                "auc": roc_res["auc"],
                "eer": roc_res["eer"],
                "optimal_threshold": roc_res["optimal_threshold"],
                "tar_at_far_1e2": roc_res["tar_at_far_1e2"],
                "tar_at_far_1e3": roc_res["tar_at_far_1e3"],
                "genuine_mean": round(float(np.mean(gen_scores)), 4),
                "impostor_mean": round(float(np.mean(imp_scores)), 4),
                "n_genuine": len(gen_scores),
                "n_impostor": len(imp_scores),
            }

        summary[bb] = bb_metrics

    # Plot 1: ROC Curves (Clean)
    roc_path = os.path.join(results_dir, "exp1_roc_curves.png")
    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    for bb, (fpr, tpr, auc_val) in roc_plot_data.items():
        ax.plot(fpr, tpr, lw=2.0, label=f"{bb} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax.set_title("Experiment 1: ROC Curves Across Recognition Backbones (Clean)")
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (TAR)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)

    # Plot 2: Rank-1 Degradation Robustness Bar Chart
    bar_path = os.path.join(results_dir, "exp1_degradation_rank1.png")
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=160)
    x = np.arange(len(DEGRADATIONS))
    width = 0.8 / max(1, len(avail))
    for i, bb in enumerate(avail):
        vals = [summary[bb][d]["rank1"] * 100.0 for d in DEGRADATIONS]
        ax.bar(x + (i - (len(avail) - 1) / 2.0) * width, vals, width=width, label=bb)
    ax.set_xticks(x)
    ax.set_xticklabels(DEGRADATIONS, rotation=18, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Rank-1 Identification Accuracy (%)")
    ax.set_title("Experiment 1: Rank-1 Robustness Under Controlled Degradations")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(bar_path)
    plt.close(fig)

    # Plot 3: Genuine vs Impostor Cosine Distributions
    dist_path = os.path.join(results_dir, "exp1_score_distributions.png")
    n_bb = len(dist_plot_data)
    fig, axes = plt.subplots(1, max(1, n_bb), figsize=(5 * max(1, n_bb), 4.2), dpi=160, squeeze=False)
    for idx, (bb, (g, imp)) in enumerate(dist_plot_data.items()):
        ax = axes[0, idx]
        ax.hist(imp, bins=25, alpha=0.65, density=True, label="Impostor", color="#ef4444")
        ax.hist(g, bins=25, alpha=0.65, density=True, label="Genuine", color="#22c55e")
        opt_t = summary[bb]["clean"]["optimal_threshold"]
        ax.axvline(opt_t, color="#3b82f6", linestyle="--", lw=1.5, label=f"EER thresh={opt_t:.2f}")
        ax.set_title(bb)
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Genuine vs. Impostor Cosine Similarity Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(dist_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "backbones": summary,
        "plots": {
            "roc": "exp1_roc_curves.png",
            "degradation_rank1": "exp1_degradation_rank1.png",
            "score_distributions": "exp1_score_distributions.png",
        },
    }
