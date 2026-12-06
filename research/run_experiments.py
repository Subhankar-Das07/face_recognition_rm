"""
run_experiments.py — Single CLI runner for all Deep Learning Face Recognition research experiments.

Usage:
    python -m research.run_experiments --download-sample --quick
    python -m research.run_experiments --only exp1,exp5
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Set

from face_engine.config import RESEARCH_RESULTS_DIR
from face_engine.embedder import FaceEmbedder
from face_engine.liveness import FaceLivenessDetector
from face_engine.ort_utils import detect_physical_cores
from face_engine.quality import FaceQualityAssessor
from research.dataset_utils import (
    DEFAULT_DATASET_DIR,
    DEFAULT_SPOOF_DIR,
    ensure_lfw_sample_dataset,
    load_labeled_samples,
)
from research.exp_backbones import run_backbone_benchmark
from research.exp_fiqa_edc import run_fiqa_edc_ablation
from research.exp_geometry_latency import run_geometry_and_latency
from research.exp_liveness import run_pad_benchmark
from research.exp_rag_consensus import run_rag_consensus_ablation
from research.report import write_research_outputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("research_runner")


def run_all(
    download_sample: bool = False,
    quick: bool = False,
    only: OptionalSet[str] = None,
    dataset_dir: str = DEFAULT_DATASET_DIR,
    spoof_dir: str = DEFAULT_SPOOF_DIR,
    results_dir: str = RESEARCH_RESULTS_DIR,
) -> dict:
    t_start = time.perf_counter()
    os.makedirs(results_dir, exist_ok=True)

    if download_sample or not os.path.exists(dataset_dir) or not os.listdir(dataset_dir):
        ensure_lfw_sample_dataset(
            dataset_dir=dataset_dir,
            min_faces_per_person=12,
            max_identities=8 if quick else 15,
            max_per_person=8 if quick else 15,
        )

    embedder = FaceEmbedder()
    embedder.warmup()
    liveness = FaceLivenessDetector()
    liveness.warmup()
    quality_assessor = FaceQualityAssessor()
    quality_assessor.warmup()

    dataset = load_labeled_samples(
        embedder=embedder,
        dataset_dir=dataset_dir,
        max_identities=8 if quick else None,
        max_per_person=8 if quick else None,
    )
    if len(dataset) < 2:
        raise RuntimeError(
            f"Need at least 2 identities with >=2 detected faces in {dataset_dir}. "
            f"Run with --download-sample or add labeled photos."
        )

    n_samples = sum(len(v) for v in dataset.values())
    log.info("[Research] Loaded %d identities (%d aligned faces).", len(dataset), n_samples)

    selected = only or {"exp1", "exp2", "exp3", "exp4", "exp5"}
    metrics = {
        "generated_at": time.time(),
        "quick_mode": quick,
        "dataset": {
            "dir": dataset_dir,
            "n_identities": len(dataset),
            "n_samples": n_samples,
            "identities": {k: len(v) for k, v in dataset.items()},
        },
        "hardware": {
            "provider": embedder.active_provider,
            "physical_cores": detect_physical_cores(),
        },
    }

    if "exp1" in selected:
        log.info("[Research] Running Experiment 1: Backbone & Degradation Robustness...")
        metrics["exp1_backbones"] = run_backbone_benchmark(embedder, dataset, results_dir)

    if "exp2" in selected:
        log.info("[Research] Running Experiment 2: FIQA EDC Curves...")
        metrics["exp2_fiqa_edc"] = run_fiqa_edc_ablation(
            embedder, quality_assessor, dataset, results_dir
        )

    if "exp3" in selected:
        log.info("[Research] Running Experiment 3: Multi-Sample RAG & Temporal Consensus...")
        metrics["exp3_rag_consensus"] = run_rag_consensus_ablation(
            embedder, quality_assessor, dataset, results_dir
        )

    if "exp4" in selected:
        log.info("[Research] Running Experiment 4: Presentation Attack Detection (PAD)...")
        metrics["exp4_liveness"] = run_pad_benchmark(
            embedder, liveness, results_dir, spoof_dir=spoof_dir
        )

    if "exp5" in selected:
        log.info("[Research] Running Experiment 5: Embedding Geometry & Latency Profiler...")
        metrics["exp5_geometry_latency"] = run_geometry_and_latency(
            embedder,
            liveness,
            quality_assessor,
            dataset,
            results_dir,
            n_iters=10 if quick else 25,
        )

    metrics["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    metrics_path, report_path = write_research_outputs(metrics, results_dir)
    log.info("[Research] Saved metrics -> %s and report -> %s (%.2fs)", metrics_path, report_path, metrics["elapsed_sec"])
    return metrics


OptionalSet = Set[str]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Face Recognition Deep Learning Research Lab.")
    parser.add_argument("--download-sample", action="store_true", help="Download LFW sample faces via scikit-learn.")
    parser.add_argument("--quick", action="store_true", help="Fast benchmark mode (8 identities x 8 samples).")
    parser.add_argument("--only", type=str, default="", help="Comma-separated experiments (e.g. exp1,exp5).")
    args = parser.parse_args()

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} or None
    run_all(
        download_sample=args.download_sample,
        quick=args.quick,
        only=only_set,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
