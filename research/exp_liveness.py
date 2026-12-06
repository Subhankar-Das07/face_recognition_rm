"""
exp_liveness.py — Experiment 4: Presentation Attack Detection (PAD) Benchmark.

Evaluates MiniFASNetV2 on research/spoof_dataset/{live,print,replay}/*.jpg using
ISO/IEC 30107-3 metrics: APCER, BPCER, ACER, and ROC-AUC.
Skips cleanly (without fabricating metrics) when spoof_dataset is empty or absent.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
from sklearn.metrics import auc, roc_curve

from face_engine.config import LIVENESS_THRESHOLD
from face_engine.embedder import FaceEmbedder
from face_engine.liveness import FaceLivenessDetector
from research.dataset_utils import DEFAULT_SPOOF_DIR, IMAGE_EXTS


def run_pad_benchmark(
    embedder: FaceEmbedder,
    liveness: FaceLivenessDetector,
    results_dir: str,
    spoof_dir: str = DEFAULT_SPOOF_DIR,
    threshold: float = LIVENESS_THRESHOLD,
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    root = Path(spoof_dir)
    live_dir = root / "live"
    attack_dirs = {"print": root / "print", "replay": root / "replay"}

    if not liveness.is_available:
        return {
            "status": "skipped",
            "reason": "MiniFASNetV2.onnx not present. Run: python scripts/download_models.py --models all",
        }

    live_files = sorted(f for f in live_dir.glob("*") if f.suffix.lower() in IMAGE_EXTS) if live_dir.exists() else []
    attack_files = {
        kind: (sorted(f for f in d.glob("*") if f.suffix.lower() in IMAGE_EXTS) if d.exists() else [])
        for kind, d in attack_dirs.items()
    }
    total_attacks = sum(len(v) for v in attack_files.values())

    if not live_files or total_attacks == 0:
        return {
            "status": "skipped",
            "reason": (
                f"Populate '{spoof_dir}/live/*.jpg' and '{spoof_dir}/print/*.jpg' or "
                f"'{spoof_dir}/replay/*.jpg' to run PAD (APCER/BPCER/ACER) evaluation."
            ),
            "found_live": len(live_files),
            "found_print": len(attack_files["print"]),
            "found_replay": len(attack_files["replay"]),
        }

    def _score_files(files: List[Path]) -> List[float]:
        scores: List[float] = []
        for fpath in files:
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            faces = embedder.detect_faces(img, det_threshold=0.35)
            if faces:
                bbox = max(faces, key=lambda fr: (fr.bbox[2] - fr.bbox[0]) * (fr.bbox[3] - fr.bbox[1])).bbox
            else:
                h, w = img.shape[:2]
                bbox = np.array([int(w * 0.15), int(h * 0.10), int(w * 0.85), int(h * 0.90)])
            res = liveness.check(img, bbox, threshold=threshold, enabled=True)
            scores.append(res.live_score)
        return scores

    live_scores = _score_files(live_files)
    attack_scores_by_type = {k: _score_files(v) for k, v in attack_files.items() if v}

    if not live_scores or not any(attack_scores_by_type.values()):
        return {"status": "skipped", "reason": "No readable images found in spoof_dataset."}

    # BPCER: fraction of bonafide (live) wrongly rejected as spoof (< threshold)
    bpcer = float(np.mean([1.0 if s < threshold else 0.0 for s in live_scores]))

    # APCER: max attack error rate across attack species (ISO/IEC 30107-3)
    apcer_per_species = {
        kind: round(float(np.mean([1.0 if s >= threshold else 0.0 for s in scs])), 4)
        for kind, scs in attack_scores_by_type.items()
    }
    apcer = max(apcer_per_species.values())
    acer = 0.5 * (apcer + bpcer)

    all_attacks = [s for scs in attack_scores_by_type.values() for s in scs]
    y_true = np.array([1] * len(live_scores) + [0] * len(all_attacks), dtype=np.int32)
    y_score = np.array(live_scores + all_attacks, dtype=np.float32)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = float(auc(fpr, tpr))

    plot_path = os.path.join(results_dir, "exp4_pad_scores.png")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    ax.hist(live_scores, bins=20, alpha=0.65, label="Live (Bonafide)", color="#22c55e")
    ax.hist(all_attacks, bins=20, alpha=0.65, label="Presentation Attacks", color="#ef4444")
    ax.axvline(threshold, color="#3b82f6", linestyle="--", label=f"Threshold={threshold:.2f}")
    ax.set_title(f"Experiment 4: PAD Liveness Scores (ACER={acer*100:.2f}%, AUC={roc_auc:.4f})")
    ax.set_xlabel("MiniFASNetV2 Live Probability")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)

    return {
        "status": "ok",
        "threshold": threshold,
        "n_live": len(live_scores),
        "n_attacks": len(all_attacks),
        "bpcer": round(bpcer, 4),
        "apcer": round(apcer, 4),
        "apcer_by_species": apcer_per_species,
        "acer": round(acer, 4),
        "roc_auc": round(roc_auc, 4),
        "plots": {"pad_scores": "exp4_pad_scores.png"},
    }
