"""
report.py — Write structured metrics.json and academic Markdown RESEARCH_REPORT.md.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict


def write_research_outputs(metrics: Dict[str, Any], results_dir: str) -> tuple[str, str]:
    os.makedirs(results_dir, exist_ok=True)
    metrics_path = os.path.join(results_dir, "metrics.json")
    report_path = os.path.join(results_dir, "RESEARCH_REPORT.md")

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        "# Deep Learning Face Recognition & Vector-RAG — Experimental Report",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Dataset:** {metrics.get('dataset', {}).get('n_identities', 0)} identities, "
        f"{metrics.get('dataset', {}).get('n_samples', 0)} aligned samples  ",
        f"**Hardware:** {metrics.get('hardware', {}).get('provider', 'CPU')} "
        f"({metrics.get('hardware', {}).get('physical_cores', '?')} physical cores)",
        "",
        "---",
        "",
    ]

    # Experiment 1
    exp1 = metrics.get("exp1_backbones")
    if exp1:
        lines.append("## 1. Backbone & Degradation Robustness Benchmark")
        lines.append("")
        lines.append("| Backbone | Condition | Rank-1 | ROC-AUC | EER | TAR@FAR=1e-2 |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for bb, conds in exp1.get("backbones", {}).items():
            for cond, m in conds.items():
                lines.append(
                    f"| `{bb}` | `{cond}` | {m['rank1']*100:.1f}% | {m['auc']:.4f} | "
                    f"{m['eer']:.4f} | {m['tar_at_far_1e2']:.4f} |"
                )
        lines.extend([
            "",
            "![ROC Curves](exp1_roc_curves.png)",
            "![Degradation Rank-1](exp1_degradation_rank1.png)",
            "![Score Distributions](exp1_score_distributions.png)",
            "",
        ])

    # Experiment 2
    exp2 = metrics.get("exp2_fiqa_edc")
    if exp2:
        lines.append("## 2. Face Image Quality Assessment (FIQA) — EDC Ablation")
        lines.append("")
        lines.append("| Quality Signal | pAUC (0–50%) | FNMR @ 0% | FNMR @ 30% | FNMR @ 50% |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, m in exp2.get("methods", {}).items():
            lines.append(
                f"| `{name}` | {m['pauc_0_50']:.5f} | {m['fnmr_at_0pct']*100:.2f}% | "
                f"{m['fnmr_at_30pct']*100:.2f}% | {m['fnmr_at_50pct']*100:.2f}% |"
            )
        lines.extend(["", "![EDC Curves](exp2_fiqa_edc.png)", ""])

    # Experiment 3
    exp3 = metrics.get("exp3_rag_consensus")
    if exp3:
        lines.append("## 3. Multi-Sample Prototype & Temporal Consensus Ablation")
        lines.append("")
        lines.append("| Shot Count | Retrieval Mode | Rank-1 | Mean Cosine Margin |")
        lines.append("|---|---|---:|---:|")
        for shot, modes in exp3.get("shot_retrieval", {}).items():
            for mode, m in modes.items():
                lines.append(f"| `{shot}` | `{mode}` | {m['rank1']*100:.1f}% | {m['mean_margin']:.4f} |")
        lines.append("")
        lines.append("| Consensus Votes | Time-to-Lock (frames) | False Accept Rate | ID Flips/Track |")
        lines.append("|---|---:|---:|---:|")
        for _, m in exp3.get("temporal_consensus", {}).items():
            lines.append(
                f"| {m['min_votes']} | {m['mean_time_to_lock_frames']:.2f} | "
                f"{m['false_accept_rate']*100:.2f}% | {m['id_flips_per_track']:.3f} |"
            )
        lines.extend(["", "![RAG & Consensus Ablation](exp3_rag_consensus.png)", ""])

    # Experiment 4
    exp4 = metrics.get("exp4_liveness")
    if exp4:
        lines.append("## 4. Presentation Attack Detection (PAD) Benchmark")
        lines.append("")
        if exp4.get("status") == "ok":
            lines.append(
                f"- **APCER:** {exp4['apcer']*100:.2f}% | **BPCER:** {exp4['bpcer']*100:.2f}% | "
                f"**ACER:** {exp4['acer']*100:.2f}% | **ROC-AUC:** {exp4['roc_auc']:.4f}"
            )
            lines.extend(["", "![PAD Scores](exp4_pad_scores.png)", ""])
        else:
            lines.append(f"*Skipped:* {exp4.get('reason')}")
            lines.append("")

    # Experiment 5
    exp5 = metrics.get("exp5_geometry_latency")
    if exp5:
        g = exp5.get("geometry", {})
        lat = exp5.get("latency", {})
        lines.append("## 5. Embedding Geometry & Per-Stage Latency")
        lines.append("")
        lines.append(
            f"- **Projection:** {g.get('projection')} | **Silhouette Score:** {g.get('silhouette_score')} | "
            f"**Mean Intra-Class Cosine:** {g.get('mean_intra_class_cosine')} | "
            f"**Mean Impostor Margin:** {g.get('mean_impostor_margin')}"
        )
        lines.append(
            f"- **Uncommitted Frame (Full DL):** {lat.get('uncommitted_frame_ms')} ms "
            f"({lat.get('uncommitted_fps')} FPS) | "
            f"**Steady Tracked Frame (SCRFD+ByteTrack):** {lat.get('steady_tracked_frame_ms')} ms "
            f"({lat.get('steady_tracked_fps')} FPS)"
        )
        lines.append("")
        lines.append("| Pipeline Stage | Mean (ms) | P50 (ms) | P95 (ms) |")
        lines.append("|---|---:|---:|---:|")
        for stage, st in lat.get("stages", {}).items():
            lines.append(f"| {stage} | {st['mean_ms']:.2f} | {st['p50_ms']:.2f} | {st['p95_ms']:.2f} |")
        lines.extend([
            "",
            "![t-SNE Clusters](exp5_tsne_clusters.png)",
            "![Latency Breakdown](exp5_latency_breakdown.png)",
            "",
        ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return metrics_path, report_path
