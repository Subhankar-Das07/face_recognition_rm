"""
generate_ieee_figures.py — Publication-Grade 300 DPI IEEE & Project Report Figure Generator.

Reads:
    - research/results/metrics.json
    - research/results/metrics_ieee_extensions.json
    - research/dataset/ (for 2D t-SNE scatter plot)

Outputs (300 DPI, Times New Roman, saved to research/ieee_figures/):
    1. fig_arch_system.png
    2. fig_proposed_flowchart.png
    3. fig_exp1_backbones.png
    4. fig_exp2_fiqa_edc.png
    5. fig_exp3_rag_consensus.png
    6. fig_exp5_latency_amortization.png
    7. fig_exp5_embedding_geometry.png
    8. fig_report_gantt.png
    9. fig_report_taxonomy.png
   (10. fig_exp4_liveness_roc.png if exp4_liveness.status == 'ok')
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from face_engine.config import RESEARCH_DIR, RESEARCH_RESULTS_DIR
from face_engine.embedder import FaceEmbedder
from research.dataset_utils import DEFAULT_DATASET_DIR, load_labeled_samples

# ── IEEE Matplotlib Typography & Colorblind-Safe Palette ──────────────────────
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
    }
)

IEEE_COLORS = {
    "navy": "#004488",
    "sky": "#33BBEE",
    "teal": "#009988",
    "orange": "#EE7733",
    "red": "#CC3311",
    "purple": "#AA3377",
    "gray": "#64748B",
    "light_bg": "#F8FAFC",
    "border": "#334155",
}

FIGURES_DIR = os.path.join(RESEARCH_DIR, "ieee_figures")


# ── Drawing Primitives for Block Diagrams & Flowcharts ────────────────────────

def _box(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#EFF6FF",
    ec: str = "#004488",
    tc: str = "#0F172A",
    fs: float = 8.8,
    lw: float = 1.3,
    bold: bool = False,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        zorder=4,
    )
    return patch


def _diamond(
    ax,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#FEF3C7",
    ec: str = "#B45309",
    fs: float = 8.4,
) -> Polygon:
    pts = np.array(
        [
            [cx, cy + h / 2.0],
            [cx + w / 2.0, cy],
            [cx, cy - h / 2.0],
            [cx - w / 2.0, cy],
        ]
    )
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A", zorder=4)
    return poly


def _arrow(
    ax,
    p1: tuple,
    p2: tuple,
    label: str = "",
    lpos: tuple = (0.0, 0.0),
    color: str = "#334155",
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color=color,
        linewidth=1.25,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) * 0.5 + lpos[0]
        my = (p1[1] + p2[1]) * 0.5 + lpos[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=5,
        )


# ── Figure 1: System Architecture Block Diagram ───────────────────────────────

def make_fig_arch_system(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    # Background Zone Containers
    zones = [
        (0.2, 1.3, 2.35, 4.9, "#F8FAFC", "#94A3B8", "Input Modalities"),
        (2.85, 3.7, 8.2, 2.5, "#EFF6FF", "#93C5FD", "Fast Frame-Rate Front-End (Every Frame)"),
        (2.85, 0.35, 8.2, 2.95, "#F0FDF4", "#86EFAC", "Track-Decoupled Biometric Core (Stride mod 3)"),
        (11.35, 0.35, 2.45, 5.85, "#FFF7ED", "#FDBA74", "Vector-RAG & Outputs"),
    ]
    for zx, zy, zw, zh, zfc, zec, ztitle in zones:
        grp = FancyBboxPatch(
            (zx, zy), zw, zh,
            boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=zfc, edgecolor=zec, linewidth=1.1, linestyle="--", zorder=1
        )
        ax.add_patch(grp)
        tx = zx + zw - 0.15 if "Decoupled" in ztitle else zx + 0.15
        ha_align = "right" if "Decoupled" in ztitle else "left"
        ax.text(tx, zy + zh - 0.18, ztitle, fontsize=9.0, fontweight="bold", color="#1E293B", va="top", ha=ha_align)

    # Input Modalities
    _box(ax, 1.37, 5.1, 2.0, 0.72, "Browser Webcam\n(WebSocket JPEG 90ms)", fc="#FFFFFF", ec=IEEE_COLORS["navy"], fs=8.3)
    _box(ax, 1.37, 4.1, 2.0, 0.72, "Server Cam / RTSP\n(ThreadedCamera LIFO)", fc="#FFFFFF", ec=IEEE_COLORS["navy"], fs=8.3)
    _box(ax, 1.37, 3.1, 2.0, 0.72, "Video Upload\n(Sequential FIFO)", fc="#FFFFFF", ec=IEEE_COLORS["navy"], fs=8.3)
    _box(ax, 1.37, 2.1, 2.0, 0.72, "Static Image / Research\n(HTTP POST / LFW Batch)", fc="#FFFFFF", ec=IEEE_COLORS["navy"], fs=8.3)

    # Fast Front-End
    _box(ax, 4.05, 4.95, 2.0, 1.15, "SCRFD Detector\n(det_10g / det_500m)\n640x640 RGB + NMS", fc="#DBEAFE", ec=IEEE_COLORS["navy"], bold=True, fs=8.5)
    _box(ax, 6.65, 4.95, 2.15, 1.15, "5-Pt Quality & Pose\nGates + Umeyama\n112x112 Alignment", fc="#DBEAFE", ec=IEEE_COLORS["navy"], bold=True, fs=8.5)
    _box(ax, 9.4, 4.95, 2.25, 1.15, "Custom ByteTrack\n(8-D Kalman Filter +\n2-Stage Hungarian IoU)", fc="#DBEAFE", ec=IEEE_COLORS["navy"], bold=True, fs=8.5)

    # Decoupled Core
    _box(ax, 4.1, 2.15, 1.95, 0.98, "Commit & Stride\nGate\n(Uncommitted & mod 3)", fc="#FEF3C7", ec="#B45309", bold=True, fs=8.3)
    _box(ax, 6.5, 2.15, 1.95, 0.98, "MiniFASNetV2 PAD\n(2.7x Crop, 80x80)\nLive Score >= 0.50", fc="#FEE2E2", ec=IEEE_COLORS["red"], bold=True, fs=8.3)
    _box(ax, 9.1, 2.15, 2.15, 0.98, "Pluggable Backbone\nArcFace R50 / MBF /\nAdaFace IR-50 (512-d)", fc="#DCFCE7", ec=IEEE_COLORS["teal"], bold=True, fs=8.3)
    _box(ax, 6.5, 0.88, 2.3, 0.76, "Hybrid FIQA Telemetry\neDifFIQA-T + Norm + Pose", fc="#E0F2FE", ec=IEEE_COLORS["sky"], bold=True, fs=8.2)
    _box(ax, 9.45, 0.88, 2.55, 0.76, "Temporal Consensus\n(8-Frame Window >= 3 Votes)\n+ Quality-Weighted Centroid", fc="#DCFCE7", ec=IEEE_COLORS["teal"], bold=True, fs=8.1)

    # Vector-RAG & Outputs
    _box(ax, 12.57, 5.15, 2.1, 0.95, "FastAPI Outputs\nMJPEG / WS Overlay /\nSession Events JSON", fc="#FFFFFF", ec=IEEE_COLORS["orange"], bold=True, fs=8.4)
    _box(ax, 12.57, 3.65, 2.1, 1.05, "FAISS IndexFlatIP\nExact Cosine Retrieval\n(tau=0.40, delta>=0.02)", fc="#FFEDD5", ec=IEEE_COLORS["orange"], bold=True, fs=8.4)
    _box(ax, 12.57, 2.2, 2.1, 0.95, "Persistent Disk Store\nidentities.json, .npz,\nfaces.faiss (Per Backbone)", fc="#FFFFFF", ec=IEEE_COLORS["orange"], fs=8.2)
    _box(ax, 12.57, 0.9, 2.1, 0.85, "Pending Unknown Queue\n(sim >= 0.38, max 40)\n1-Click Approval UI", fc="#FFFFFF", ec=IEEE_COLORS["purple"], fs=8.2)

    # Arrows
    for y_in in (5.1, 4.1, 3.1, 2.1):
        _arrow(ax, (2.37, y_in), (3.05, 4.95), color="#475569")
    _arrow(ax, (5.05, 4.95), (5.57, 4.95))
    _arrow(ax, (7.72, 4.95), (8.27, 4.95))
    _arrow(ax, (10.52, 4.95), (11.52, 5.15), label="Committed\nCache", lpos=(0.0, 0.32), color=IEEE_COLORS["teal"])
    _arrow(ax, (9.4, 4.37), (4.1, 2.65), label="Uncommitted\nTracks", lpos=(-0.3, 0.25), color="#B45309")
    _arrow(ax, (5.08, 2.15), (5.52, 2.15))
    _arrow(ax, (7.48, 2.15), (8.02, 2.15), label="LIVE", lpos=(0.0, 0.2), color=IEEE_COLORS["teal"])
    _arrow(ax, (9.1, 1.66), (7.65, 1.15), color=IEEE_COLORS["sky"])
    _arrow(ax, (7.65, 0.88), (8.17, 0.88))
    _arrow(ax, (10.72, 1.0), (11.52, 3.3), label="Query", lpos=(-0.22, 0.1), color=IEEE_COLORS["orange"])
    _arrow(ax, (12.57, 3.12), (12.57, 2.68), color=IEEE_COLORS["orange"])
    _arrow(ax, (12.57, 4.17), (12.57, 4.67), color=IEEE_COLORS["orange"])
    _arrow(ax, (10.72, 0.72), (11.52, 0.9), label="Unknown", lpos=(0.0, -0.22), color=IEEE_COLORS["purple"])

    ax.set_title("Decoupled Pure-ONNX Runtime Face Recognition, Anti-Spoofing, FIQA & Vector-RAG Architecture", pad=8)
    out_path = os.path.join(out_dir, "fig_arch_system.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 2: Proposed Decision Flowchart ─────────────────────────────────────

def make_fig_proposed_flowchart(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(11.8, 12.2), dpi=300)
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 13.5)
    ax.axis("off")

    _box(ax, 4.7, 12.85, 6.2, 0.68, "Input BGR Frame -> SCRFD Detection +\n5-Pt Quality Gates + ByteTrack Update", fc="#DBEAFE", ec=IEEE_COLORS["navy"], bold=True, fs=8.8)

    _diamond(ax, 4.7, 11.4, 3.3, 1.05, "Track Committed?\n(cached result valid)", fc="#FEF3C7", ec="#B45309")
    _box(ax, 9.6, 11.4, 3.7, 0.68, "Return Cached RecognitionResult\n(Skip Liveness, Backbone, FIQA, FAISS)", fc="#DCFCE7", ec=IEEE_COLORS["teal"], bold=True, fs=8.4)

    _diamond(ax, 4.7, 9.7, 3.3, 1.05, "Passes Quality Gate?\n(w,h>=24, Lap>=20, Q>=0.35)", fc="#FEF3C7", ec="#B45309")
    _box(ax, 9.6, 9.7, 3.7, 0.65, "status = 'low_quality'\n(No Heavy DL Executed)", fc="#F1F5F9", ec=IEEE_COLORS["gray"], bold=True, fs=8.5)

    _diamond(ax, 4.7, 8.0, 3.3, 1.05, "Recognition Stride?\n(frame_idx % 3 == 0 or low_fps)", fc="#FEF3C7", ec="#B45309")
    _box(ax, 9.6, 8.0, 3.7, 0.65, "Return last_result or\nstatus = 'scanning (buf/4)'", fc="#E0F2FE", ec=IEEE_COLORS["sky"], bold=True, fs=8.5)

    _diamond(ax, 4.7, 6.3, 3.3, 1.05, "MiniFASNetV2 PAD\n(live_score >= 0.50?)", fc="#FEE2E2", ec=IEEE_COLORS["red"])
    _box(ax, 9.6, 6.3, 3.7, 0.68, "status = 'spoof'\n(Block Embedding & Enrollment)", fc="#FEE2E2", ec=IEEE_COLORS["red"], bold=True, fs=8.5)

    _box(ax, 4.7, 4.85, 5.4, 0.72, "Extract 512-d Backbone Embedding + eDifFIQA-T Score\nBuffer (emb, crop, combined_quality) in Tracker (cap 10)", fc="#E0F2FE", ec=IEEE_COLORS["navy"], bold=True, fs=8.5)

    _diamond(ax, 4.7, 3.45, 3.7, 1.15, "Single-Frame FAISS Hit >= 0.40\n& Margin >= 0.02 & Votes >= 3?", fc="#FEF3C7", ec="#B45309")
    _box(ax, 9.6, 3.45, 3.7, 0.72, "Commit Identity + Update\nAppearances -> status = 'recognised'", fc="#DCFCE7", ec=IEEE_COLORS["teal"], bold=True, fs=8.4)

    _diamond(ax, 4.7, 1.85, 3.7, 1.1, "Candidate Buffer >= 4 Samples?\n(Prototype Sim >= 0.40?)", fc="#FEF3C7", ec="#B45309")
    _box(ax, 9.6, 1.85, 3.7, 0.72, "If Proto >= 0.40: Commit Track\nElse If auto_enroll & frontal: Enroll", fc="#DCFCE7", ec=IEEE_COLORS["teal"], fs=8.2)

    _diamond(ax, 4.7, 0.5, 3.1, 0.85, "is_frontal == True?", fc="#FEF3C7", ec="#B45309", fs=8.2)
    _box(ax, 1.15, 0.5, 2.2, 0.68, "status = 'unknown'\n(Non-Frontal)", fc="#FFEDD5", ec=IEEE_COLORS["orange"], fs=8.2)
    _box(ax, 9.6, 0.5, 3.7, 0.68, "Queue/Merge in Pending Unknowns\n(cos >= 0.38) -> status = 'unknown'", fc="#FFEDD5", ec=IEEE_COLORS["orange"], bold=True, fs=8.2)

    # Arrows
    _arrow(ax, (4.7, 12.51), (4.7, 11.92))
    _arrow(ax, (6.35, 11.4), (7.75, 11.4), label="Yes", lpos=(0, 0.16), color=IEEE_COLORS["teal"])
    _arrow(ax, (4.7, 10.87), (4.7, 10.22), label="No", lpos=(0.25, 0))
    _arrow(ax, (6.35, 9.7), (7.75, 9.7), label="No", lpos=(0, 0.16), color=IEEE_COLORS["gray"])
    _arrow(ax, (4.7, 9.17), (4.7, 8.52), label="Yes", lpos=(0.25, 0))
    _arrow(ax, (6.35, 8.0), (7.75, 8.0), label="No", lpos=(0, 0.16), color=IEEE_COLORS["sky"])
    _arrow(ax, (4.7, 7.47), (4.7, 6.82), label="Yes", lpos=(0.25, 0))
    _arrow(ax, (6.35, 6.3), (7.75, 6.3), label="No (Spoof)", lpos=(0, 0.18), color=IEEE_COLORS["red"])
    _arrow(ax, (4.7, 5.77), (4.7, 5.21), label="Yes (Live)", lpos=(0.45, 0), color=IEEE_COLORS["teal"])
    _arrow(ax, (4.7, 4.49), (4.7, 4.02))
    _arrow(ax, (6.55, 3.45), (7.75, 3.45), label="Yes", lpos=(0, 0.16), color=IEEE_COLORS["teal"])
    _arrow(ax, (4.7, 2.87), (4.7, 2.40), label="No", lpos=(0.25, 0))
    _arrow(ax, (6.55, 1.85), (7.75, 1.85), label="Hit / Auto", lpos=(0, 0.18), color=IEEE_COLORS["teal"])
    _arrow(ax, (4.7, 1.30), (4.7, 0.92), label="No Match", lpos=(0.45, 0))
    _arrow(ax, (3.15, 0.5), (2.25, 0.5), label="No", lpos=(0, 0.2), color=IEEE_COLORS["orange"])
    _arrow(ax, (6.25, 0.5), (7.75, 0.5), label="Yes", lpos=(0, 0.16), color=IEEE_COLORS["orange"])

    ax.set_title("Decision Flowchart of Track-Gated Recognition, Quality-Weighted Fallback & Pending Routing", pad=8)
    out_path = os.path.join(out_dir, "fig_proposed_flowchart.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 3: Exp 1 Backbones & Degradation Benchmark ─────────────────────────

def make_fig_exp1_backbones(ext_metrics: dict, out_dir: str) -> str:
    exp1b = ext_metrics["exp1b_3fold_classification"]
    backbones_data = exp1b["backbones"]
    roc_data = exp1b["roc_curves_fold0"]

    bb_order = [b for b in ("arcface_r50", "arcface_mobile", "adaface_ir50") if b in backbones_data]
    bb_labels = {
        "arcface_r50": "ArcFace ResNet-50",
        "arcface_mobile": "ArcFace MobileFaceNet",
        "adaface_ir50": "AdaFace IR-50",
    }
    bb_colors = {
        "arcface_r50": IEEE_COLORS["navy"],
        "arcface_mobile": IEEE_COLORS["sky"],
        "adaface_ir50": IEEE_COLORS["teal"],
    }
    degs = ["clean", "low_res_32", "blur_sigma2", "blur_sigma4", "low_light", "occlusion"]
    deg_labels = ["Clean", "Low-Res\n(32x32)", "Blur\n(σ=2)", "Blur\n(σ=4)", "Low-Light", "Occlusion"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300)

    # Panel (a): 3-Fold Rank-1 Grouped Bar Chart
    x = np.arange(len(degs))
    width = 0.25
    for idx, bb in enumerate(bb_order):
        means = [backbones_data[bb][d]["rank1_mean"] * 100.0 for d in degs]
        stds = [backbones_data[bb][d]["rank1_std"] * 100.0 for d in degs]
        offset = (idx - (len(bb_order) - 1) / 2.0) * width
        bars = ax1.bar(
            x + offset,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            color=bb_colors[bb],
            edgecolor="#1E293B",
            linewidth=0.6,
            label=bb_labels[bb],
            error_kw={"elinewidth": 0.9, "ecolor": "#1E293B"},
        )
        for rect, val in zip(bars, means):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height() + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=90 if val > 15 else 0,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(deg_labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("3-Fold Mean Rank-1 Accuracy (%)")
    ax1.set_title("(a) Rank-1 Accuracy Across Controlled Degradations", pad=30)
    ax1.grid(axis="y")
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=8.6,
    )

    # Panel (b): Log-FAR ROC Curves under Severe Degradations
    for bb in bb_order:
        for deg, ls, tag in (("blur_sigma4", "-", "Blur σ=4"), ("low_res_32", "--", "Low-Res 32")):
            curve = roc_data[bb][deg]
            fpr = np.clip(np.asarray(curve["fpr"], dtype=np.float64), 1e-4, 1.0)
            tpr = np.asarray(curve["tpr"], dtype=np.float64)
            auc_val = backbones_data[bb][deg]["auc_mean"]
            ax2.semilogx(
                fpr,
                tpr * 100.0,
                linestyle=ls,
                color=bb_colors[bb],
                linewidth=1.8,
                label=f"{bb_labels[bb]} ({tag}, AUC={auc_val:.3f})",
            )

    ax2.axvline(1e-3, color=IEEE_COLORS["red"], linestyle=":", linewidth=1.2, label="FAR = 1e-3")
    ax2.set_xlim(1e-4, 1.0)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("False Accept Rate — FAR (log scale)")
    ax2.set_ylabel("True Accept Rate — TAR (%)")
    ax2.set_title("(b) ROC Curves Under Severe Degradation (Log-FAR)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    out_path = os.path.join(out_dir, "fig_exp1_backbones.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 4: Exp 2 FIQA EDC Curves ───────────────────────────────────────────

def make_fig_exp2_fiqa_edc(ext_metrics: dict, out_dir: str) -> str:
    exp2b = ext_metrics["exp2b_composite_fiqa_edc"]
    fracs = np.asarray(exp2b["discard_fracs"], dtype=np.float64) * 100.0
    methods = exp2b["methods"]

    order = [
        ("random", "Random Discard", IEEE_COLORS["gray"], "--", "x"),
        ("laplacian_blur", "Laplacian Variance", IEEE_COLORS["orange"], "-.", "s"),
        ("embedding_l2_norm", "Pre-Norm ||e||₂", IEEE_COLORS["sky"], ":", "^"),
        ("ediffiqa_t", "eDifFIQA-T (Neural)", IEEE_COLORS["teal"], "-", "D"),
        ("composite_fiqa", "Proposed Composite FIQA", IEEE_COLORS["navy"], "-", "o"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=300)
    for key, label, color, ls, marker in order:
        if key not in methods:
            continue
        m = methods[key]
        ys = np.asarray(m["fnmr_curve"], dtype=np.float64) * 100.0
        lw = 2.4 if key == "composite_fiqa" else 1.8
        ax.plot(
            fracs,
            ys,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=5.2,
            linewidth=lw,
            label=f"{label} (pAUC={m['pauc_0_50']:.4f})",
        )

    ax.set_xlabel("Fraction of Lowest-Quality Samples Discarded (%)")
    ax.set_ylabel("False Non-Match Rate — FNMR (%)")
    ax.set_title("Error-vs-Discard Characteristic (EDC) Ablation at Cosine Threshold τ = 0.40")
    ax.set_xlim(-1, 51)
    ax.set_ylim(0, 29.0)
    ax.grid(True)
    ax.legend(loc="upper right", frameon=True, framealpha=0.98)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig_exp2_fiqa_edc.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 5: Exp 3 Multi-Sample RAG & Temporal Consensus ─────────────────────

def make_fig_exp3_rag_consensus(core_metrics: dict, out_dir: str) -> str:
    exp3 = core_metrics["exp3_rag_consensus"]
    shot_data = exp3["shot_retrieval"]
    cons_data = exp3["temporal_consensus"]

    shots = ["1-shot", "3-shot", "5-shot"]
    modes = [
        ("exemplar_max", "Exemplar Max", IEEE_COLORS["purple"]),
        ("mean_centroid", "Mean Centroid", IEEE_COLORS["orange"]),
        ("quality_weighted_centroid", "Quality-Weighted", IEEE_COLORS["navy"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)

    # Panel (a): Shot Retrieval Cosine Margin (bars) + Rank-1 Accuracy (markers on twin axis)
    x = np.arange(len(shots))
    w = 0.25
    for idx, (m_key, m_label, color) in enumerate(modes):
        r1 = [shot_data[s][m_key]["rank1"] * 100.0 for s in shots]
        margins = [shot_data[s][m_key]["mean_margin"] for s in shots]
        offset = (idx - 1) * w
        bars = ax1.bar(x + offset, margins, width=w, color=color, edgecolor="#1E293B", linewidth=0.6, label=m_label)
        for rect, val, mg in zip(bars, r1, margins):
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                mg + 0.012,
                f"{mg:.3f}\n({val:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["1-Shot\n(Clean)", "3-Shot\n(1 Corrupt Blur)", "5-Shot\n(1 Corrupt Blur)"])
    ax1.set_ylim(0, 0.78)
    ax1.set_ylabel("Mean Cosine Margin (Top-1 minus Top-2)")
    ax1.set_title("(a) Multi-Sample Retrieval Margin & Rank-1 (%)", pad=30)
    ax1.grid(axis="y")
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.2,
        frameon=True,
        framealpha=0.96,
    )

    # Panel (b): Temporal Consensus Trade-off
    v_keys = ["votes_1", "votes_3", "votes_5"]
    vx = np.arange(len(v_keys))
    locks = [cons_data[k]["mean_time_to_lock_frames"] for k in v_keys]
    fars = [cons_data[k]["false_accept_rate"] * 100.0 for k in v_keys]
    flips = [cons_data[k]["id_flips_per_track"] for k in v_keys]

    bars2 = ax2.bar(vx - 0.16, locks, width=0.32, color=IEEE_COLORS["navy"], edgecolor="#1E293B", linewidth=0.6, label="Mean Time-to-Lock (frames)")
    ax2.set_ylabel("Mean Time-to-Lock (frames)", color=IEEE_COLORS["navy"])
    ax2.tick_params(axis="y", labelcolor=IEEE_COLORS["navy"])
    ax2.set_ylim(0, max(locks) * 1.38 + 0.5)
    for rect, val, flp in zip(bars2, locks, flips):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 0.12,
            f"{val:.2f} fr\n(flips={flp:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=IEEE_COLORS["navy"],
        )

    ax2_r = ax2.twinx()
    ax2_r.plot(vx + 0.16, fars, color=IEEE_COLORS["red"], marker="o", linewidth=2.2, markersize=6.5, label="False Accept Rate (%)")
    ax2_r.set_ylabel("Impostor False Accept Rate — FAR (%)", color=IEEE_COLORS["red"])
    ax2_r.tick_params(axis="y", labelcolor=IEEE_COLORS["red"])
    ax2_r.set_ylim(-0.3, max(max(fars) * 1.35, 3.0))
    for px, fv in zip(vx + 0.16, fars):
        ax2_r.text(px, fv + 0.15, f"{fv:.2f}%", ha="center", va="bottom", fontsize=8.3, color=IEEE_COLORS["red"], fontweight="bold")

    ax2.set_xticks(vx)
    ax2.set_xticklabels(["1 Vote\n(No Consensus)", "3 Votes\n(Default)", "5 Votes\n(Proto Fallback @4)"])
    ax2.set_title("(b) Sliding-Window Consensus: Latency vs. FAR", pad=30)
    ax2.grid(axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.2, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=2.4)
    out_path = os.path.join(out_dir, "fig_exp3_rag_consensus.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 6: Exp 5 Latency Breakdown & Multi-Face Amortization ───────────────

def make_fig_exp5_latency_amortization(core_metrics: dict, ext_metrics: dict, out_dir: str) -> str:
    stages = core_metrics["exp5_geometry_latency"]["latency"]["stages"]
    exp5b = ext_metrics["exp5b_amortization"]["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300)

    # Panel (a): Per-stage horizontal bars
    names = list(stages.keys())
    means = [stages[n]["mean_ms"] for n in names]
    p95s = [stages[n]["p95_ms"] for n in names]
    y = np.arange(len(names))

    b_m = ax1.barh(y - 0.18, means, height=0.34, color=IEEE_COLORS["navy"], edgecolor="#1E293B", linewidth=0.5, label="Mean (ms)")
    b_p = ax1.barh(y + 0.18, p95s, height=0.34, color=IEEE_COLORS["orange"], edgecolor="#1E293B", linewidth=0.5, label="P95 (ms)")
    for rect, val in zip(b_m, means):
        ax1.text(val + 0.6, rect.get_y() + rect.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=8.0)
    for rect, val in zip(b_p, p95s):
        ax1.text(val + 0.6, rect.get_y() + rect.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=8.0)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(p95s) * 1.24)
    ax1.set_xlabel("Per-Stage Inference Latency (ms)")
    ax1.set_title("(a) Per-Stage ONNX & Engine Latency Breakdown")
    ax1.grid(axis="x")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel (b): Multi-face FPS & Speedup comparison
    n_keys = ["N=1", "N=3", "N=5"]
    modes = [
        ("baseline_a", "Baseline A (Frame-by-Frame)", IEEE_COLORS["red"]),
        ("baseline_b", "Baseline B (Track + Stride-3)", IEEE_COLORS["sky"]),
        ("proposed", "Proposed (Track + Stride-3 + Commit Cache)", IEEE_COLORS["navy"]),
    ]
    x = np.arange(len(n_keys))
    w = 0.25
    max_fps = 0.0
    for idx, (m_key, m_label, color) in enumerate(modes):
        fps_vals = [exp5b[nk][m_key]["fps"] for nk in n_keys]
        sp_vals = [exp5b[nk][m_key]["speedup_vs_baseline_a"] for nk in n_keys]
        max_fps = max(max_fps, max(fps_vals))
        offset = (idx - 1) * w
        bars = ax2.bar(x + offset, fps_vals, width=w, color=color, edgecolor="#1E293B", linewidth=0.6, label=m_label)
        for rect, fv, sv in zip(bars, fps_vals, sp_vals):
            lbl = f"{fv:.1f}\n({sv:.2f}x)" if m_key != "baseline_a" else f"{fv:.1f}"
            ax2.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.4, lbl, ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["1 Face\n(960x540)", "3 Faces\n(960x540)", "5 Faces\n(960x540)"])
    ax2.set_ylim(0, max_fps * 1.50)
    ax2.set_ylabel("Effective Throughput (FPS)")
    ax2.set_title("(b) End-to-End 60-Frame Compute Amortization (CPU)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=2.4)
    out_path = os.path.join(out_dir, "fig_exp5_latency_amortization.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 7: Exp 5 Embedding Geometry & FAISS Scaling ────────────────────────

def make_fig_exp5_embedding_geometry(core_metrics: dict, ext_metrics: dict, dataset_dir: str, out_dir: str) -> str:
    geom = core_metrics["exp5_geometry_latency"]["geometry"]
    scaling = ext_metrics["exp5c_faiss_scaling"]["scaling"]

    embedder = FaceEmbedder(recognition_backbone="arcface_r50")
    embedder.warmup()
    dataset = load_labeled_samples(embedder=embedder, dataset_dir=dataset_dir)
    persons = sorted(dataset.keys())

    all_vecs = []
    all_labels = []
    for p_idx, p in enumerate(persons):
        for s in dataset[p]:
            all_vecs.append(embedder.extract_embedding_from_aligned(s.aligned_112, backbone="arcface_r50"))
            all_labels.append(p_idx)
    emb_mat = np.stack(all_vecs, axis=0)
    labels_arr = np.array(all_labels, dtype=np.int32)

    if len(emb_mat) >= 10:
        perp = max(2, min(15, (len(emb_mat) - 1) // 3))
        coords = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(emb_mat)
        proj_name = "t-SNE"
    else:
        coords = PCA(n_components=2, random_state=42).fit_transform(emb_mat)
        proj_name = "PCA"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300)

    # Panel (a): 2D Cluster Scatter
    cmap = plt.get_cmap("tab20")
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    for p_idx, p in enumerate(persons):
        mask = labels_arr == p_idx
        ax1.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=28,
            alpha=0.82,
            color=cmap(p_idx % 20),
            marker=markers[(p_idx // 20) % len(markers)],
            edgecolors="none",
        )
    info_txt = (
        f"Identities: {geom['n_identities']} | Faces: {geom['n_samples']}\n"
        f"Cosine Silhouette: {geom['silhouette_score']:.4f}\n"
        f"Intra-Class Cosine: {geom['mean_intra_class_cosine']:.4f}\n"
        f"Impostor Margin: {geom['mean_impostor_margin']:.4f}"
    )
    ax1.text(
        0.03,
        0.97,
        info_txt,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
    )
    ax1.set_xlabel(f"{proj_name} Dimension 1")
    ax1.set_ylabel(f"{proj_name} Dimension 2")
    ax1.set_title(f"(a) 512-d ArcFace ResNet-50 {proj_name} Identity Clusters")
    ax1.grid(True)

    # Panel (b): FAISS IndexFlatIP vs NumPy Scaling (Log-Log)
    n_vals = np.array([r["n_identities"] for r in scaling], dtype=np.float64)
    f_ms = np.array([r["faiss"]["mean_ms"] for r in scaling], dtype=np.float64)
    n_ms = np.array([r["numpy"]["mean_ms"] for r in scaling], dtype=np.float64)
    sp = [r["faiss_speedup_vs_numpy"] for r in scaling]

    ax2.loglog(n_vals, n_ms, marker="s", color=IEEE_COLORS["red"], linestyle="--", linewidth=2.0, markersize=6, label="NumPy Exact Dot + Argpartition")
    ax2.loglog(n_vals, f_ms, marker="o", color=IEEE_COLORS["navy"], linestyle="-", linewidth=2.2, markersize=6, label="FAISS IndexFlatIP (Exact Cosine)")
    for nv, fv, n_v, s_v in zip(n_vals, f_ms, n_ms, sp):
        if fv <= n_v:
            ax2.annotate(f"{fv:.2f} ms\n({s_v:.2f}x)", (nv, fv), textcoords="offset points", xytext=(0, -24), ha="center", fontsize=7.8, color=IEEE_COLORS["navy"])
            ax2.annotate(f"{n_v:.2f} ms", (nv, n_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, color=IEEE_COLORS["red"])
        else:
            ax2.annotate(f"{fv:.2f} ms\n({s_v:.2f}x)", (nv, fv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, color=IEEE_COLORS["navy"])
            ax2.annotate(f"{n_v:.2f} ms", (nv, n_v), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=7.8, color=IEEE_COLORS["red"])

    ax2.set_xlabel("Gallery Size N (Enrolled 512-d Identities, log scale)")
    ax2.set_ylabel("Mean Query Latency (ms, log scale)")
    ax2.set_title("(b) Top-5 Vector Retrieval Latency Scaling (FAISS vs. NumPy)")
    ax2.set_ylim(min(f_ms.min(), n_ms.min()) * 0.25, max(f_ms.max(), n_ms.max()) * 3.2)
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.4)
    out_path = os.path.join(out_dir, "fig_exp5_embedding_geometry.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 8: Report Gantt Chart ──────────────────────────────────────────────

def make_fig_report_gantt(out_dir: str) -> str:
    tasks = [
        ("1. Literature Survey & IEEE Gap Analysis", 1, 3, IEEE_COLORS["gray"]),
        ("2. Pure-ONNX SCRFD & Alignment Engine", 3, 3, IEEE_COLORS["navy"]),
        ("3. Custom 8-D Kalman + ByteTrack Module", 5, 3, IEEE_COLORS["sky"]),
        ("4. MiniFASNetV2 PAD & eDifFIQA-T Integration", 7, 3, IEEE_COLORS["red"]),
        ("5. FAISS Vector-RAG & Consensus Recognizer", 9, 3, IEEE_COLORS["teal"]),
        ("6. FastAPI, WebSocket & Research Dashboard UI", 11, 2.5, IEEE_COLORS["orange"]),
        ("7. 5-Exp Ablation Suite & Benchmark Validation", 12.5, 2.5, IEEE_COLORS["purple"]),
        ("8. IEEE Paper & Project Report Preparation", 14, 2.5, IEEE_COLORS["navy"]),
    ]

    fig, ax = plt.subplots(figsize=(11.0, 4.7), dpi=300)
    y = np.arange(len(tasks))
    for idx, (label, start, dur, color) in enumerate(tasks):
        ax.barh(idx, dur, left=start, height=0.58, color=color, edgecolor="#1E293B", linewidth=0.7, alpha=0.9)
        ax.text(start + dur + 0.15, idx, f"W{start:.0f}–W{start + dur:.1f}".replace(".0", ""), va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels([t[0] for t in tasks])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 17.8)
    ax.set_xticks(range(1, 17))
    ax.set_xticklabels([f"W{w}" for w in range(1, 17)])
    ax.set_xlabel("Semester Project Timeline (Weeks)")
    ax.set_title("Project Execution Schedule & Milestone Gantt Chart")
    ax.grid(axis="x")

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig_report_gantt.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Figure 9: Report Taxonomy Diagram ─────────────────────────────────────────

def make_fig_report_taxonomy(out_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    _box(ax, 7.0, 6.25, 6.2, 0.72, "Real-Time Biometric Face Recognition & Vector-RAG Taxonomy", fc="#DBEAFE", ec=IEEE_COLORS["navy"], bold=True, fs=10.2)

    pillars = [
        (1.85, "1. Detection & Alignment", [
            ("Classical\n(Haar / HOG)", "#F1F5F9", "#64748B"),
            ("Two-Stage\n(MTCNN)", "#F1F5F9", "#64748B"),
            ("Anchor-Free FPN\n(RetinaFace / SCRFD)*", "#DBEAFE", IEEE_COLORS["navy"]),
        ]),
        (5.28, "2. Multi-Object Tracking", [
            ("Per-Frame Stateless\n(No Tracking)", "#F1F5F9", "#64748B"),
            ("SORT / DeepSORT\n(Re-ID CNN)", "#F1F5F9", "#64748B"),
            ("Two-Stage ByteTrack\n(Kalman + IoU)*", "#E0F2FE", IEEE_COLORS["sky"]),
        ]),
        (8.72, "3. Spoof & Quality Gating", [
            ("Heuristic Only\n(Laplacian / Pose)", "#F1F5F9", "#64748B"),
            ("Single-Signal Norm /\nNeural FIQA", "#F1F5F9", "#64748B"),
            ("MiniFASNetV2 +\nComposite FIQA*", "#FEE2E2", IEEE_COLORS["red"]),
        ]),
        (12.15, "4. Embedding & Vector-RAG", [
            ("ArcFace / AdaFace\nBackbones*", "#DCFCE7", IEEE_COLORS["teal"]),
            ("Exemplar Max vs.\nMean Centroid", "#F1F5F9", "#64748B"),
            ("Quality-Weighted FAISS\n+ Consensus*", "#DCFCE7", IEEE_COLORS["teal"]),
        ]),
    ]

    for px, ptitle, leaves in pillars:
        _box(ax, px, 4.75, 3.05, 0.7, ptitle, fc="#EFF6FF", ec=IEEE_COLORS["navy"], bold=True, fs=8.8)
        _arrow(ax, (7.0, 5.89), (px, 5.10), color="#334155")
        for idx, (ltxt, lfc, lec) in enumerate(leaves):
            ly = 3.45 - idx * 1.15
            is_sel = ltxt.endswith("*")
            _box(ax, px, ly, 3.05, 0.84, ltxt.replace("*", " [Selected]"), fc=lfc, ec=lec, bold=is_sel, fs=8.0)
            _arrow(ax, (px, 4.40 if idx == 0 else (3.45 - (idx - 1) * 1.15 - 0.42)), (px, ly + 0.42), color=lec)

    ax.text(7.0, 0.25, "Note: Boxes marked [Selected] indicate the architectural components integrated in face_recognition_rm.", ha="center", fontsize=8.8, style="italic", color="#475569")
    out_path = os.path.join(out_dir, "fig_report_taxonomy.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


# ── Optional Figure 10: Exp 4 Liveness ROC & Score Distribution ───────────────

def make_fig_exp4_liveness(core_metrics: dict, out_dir: str) -> str | None:
    exp4 = core_metrics.get("exp4_liveness", {})
    if exp4.get("status") != "ok":
        return None
    # Copy/re-render not applicable unless raw scores exist; keep placeholder hook if spoof_dataset supplied
    return None


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate 300 DPI IEEE figures.")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset: arch,flowchart,exp1,exp2,exp3,latency,geometry,gantt,taxonomy")
    args = parser.parse_args()
    sel = {x.strip() for x in args.only.split(",") if x.strip()}

    os.makedirs(FIGURES_DIR, exist_ok=True)
    with open(os.path.join(RESEARCH_RESULTS_DIR, "metrics.json"), "r", encoding="utf-8") as f:
        core_metrics = json.load(f)
    with open(os.path.join(RESEARCH_RESULTS_DIR, "metrics_ieee_extensions.json"), "r", encoding="utf-8") as f:
        ext_metrics = json.load(f)

    jobs = {
        "arch": lambda: make_fig_arch_system(FIGURES_DIR),
        "flowchart": lambda: make_fig_proposed_flowchart(FIGURES_DIR),
        "exp1": lambda: make_fig_exp1_backbones(ext_metrics, FIGURES_DIR),
        "exp2": lambda: make_fig_exp2_fiqa_edc(ext_metrics, FIGURES_DIR),
        "exp3": lambda: make_fig_exp3_rag_consensus(core_metrics, FIGURES_DIR),
        "latency": lambda: make_fig_exp5_latency_amortization(core_metrics, ext_metrics, FIGURES_DIR),
        "geometry": lambda: make_fig_exp5_embedding_geometry(core_metrics, ext_metrics, DEFAULT_DATASET_DIR, FIGURES_DIR),
        "gantt": lambda: make_fig_report_gantt(FIGURES_DIR),
        "taxonomy": lambda: make_fig_report_taxonomy(FIGURES_DIR),
    }

    for name, fn in jobs.items():
        if sel and name not in sel:
            continue
        p = fn()
        print(f"[FIG] Saved {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
