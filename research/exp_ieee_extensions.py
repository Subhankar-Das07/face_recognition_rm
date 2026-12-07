"""
exp_ieee_extensions.py — Extended IEEE Benchmarks Closing Experimental Gaps.

Computes and saves research/results/metrics_ieee_extensions.json:
    - Exp 1B : 3-Fold Gallery Rotation (mean ± std Rank-1, Precision, Recall, F1, AUC, EER at tau=0.40)
    - Exp 2B : Production Composite FIQA EDC Ablation (including QualityTelemetry.combined_quality)
    - Exp 5B : End-to-End 60-Frame Multi-Face Compute Amortization (Baseline A vs Baseline B vs Proposed)
    - Exp 5C : FAISS IndexFlatIP vs NumPy Scaling Benchmark (N = 100, 1000, 10000, 50000)

Usage:
    python -m research.exp_ieee_extensions
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import faiss
import numpy as np

from face_engine.config import (
    DETECTION_THRESHOLD,
    LIVENESS_THRESHOLD,
    RECOGNITION_EVERY_N_FRAMES,
    RESEARCH_RESULTS_DIR,
    SIMILARITY_THRESHOLD,
)
from face_engine.embedder import FaceEmbedder, compute_face_quality, compute_sharpness
from face_engine.liveness import FaceLivenessDetector
from face_engine.ort_utils import detect_physical_cores
from face_engine.pipeline import FaceRecognitionPipeline
from face_engine.quality import FaceQualityAssessor
from face_engine.rag_store import FaceRAGStore
from face_engine.tracker import FaceTracker
from research.dataset_utils import (
    DEFAULT_DATASET_DIR,
    DEGRADATIONS,
    FaceSample,
    apply_degradation_112,
    load_labeled_samples,
)
from research.exp_backbones import _compute_roc_metrics
from research.exp_fiqa_edc import _edc_curve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("exp_ieee_extensions")


# ── Memory & Latency Helpers ──────────────────────────────────────────────────

def get_process_memory_mb() -> Tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using Win32 K32GetProcessMemoryInfo or psutil."""
    if os.name == "nt":
        try:
            import ctypes.wintypes as wt

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wt.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD]
            k32.K32GetProcessMemoryInfo.restype = wt.BOOL

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return (
                    round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2),
                    round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2),
                )
        except Exception:
            pass
    try:
        import psutil
        mi = psutil.Process(os.getpid()).memory_info()
        peak = getattr(mi, "peak_wset", mi.rss)
        return round(mi.rss / (1024.0 * 1024.0), 2), round(peak / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0, 0.0


def _lat_summary(samples_ms: List[float]) -> dict:
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
    }


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, max_pts: int = 250) -> dict:
    if len(fpr) <= max_pts:
        idx = np.arange(len(fpr))
    else:
        idx = np.unique(np.round(np.linspace(0, len(fpr) - 1, max_pts)).astype(int))
    return {
        "fpr": [round(float(x), 6) for x in fpr[idx]],
        "tpr": [round(float(y), 6) for y in tpr[idx]],
    }


# ── Exp 1B: 3-Fold Gallery Rotation & Classification Metrics ──────────────────

def run_exp1b_3fold(
    embedder: FaceEmbedder,
    dataset: Dict[str, List[FaceSample]],
    operating_threshold: float = SIMILARITY_THRESHOLD,
    n_folds: int = 3,
) -> dict:
    """Rotate clean enrollment gallery over sample indices 0, 1, 2 across all 6 degradations."""
    avail = [b["name"] for b in embedder.available_backbones() if b["available"]]
    persons = sorted(p for p in dataset.keys() if len(dataset[p]) >= n_folds + 1)
    if len(persons) < 2:
        raise RuntimeError("Need at least 2 identities with >= 4 aligned samples for 3-fold rotation.")

    summary: Dict[str, dict] = {}
    roc_store: Dict[str, Dict[str, dict]] = {}

    for bb in avail:
        log.info("[Exp1B] Extracting embeddings for backbone: %s", bb)
        # Precompute clean and degraded embeddings once per (person, sample_idx)
        clean_embs: Dict[str, List[np.ndarray]] = {}
        deg_embs: Dict[str, Dict[str, List[np.ndarray]]] = {deg: {} for deg in DEGRADATIONS}

        for p in persons:
            samples = dataset[p]
            clean_embs[p] = [
                embedder.extract_embedding_from_aligned(s.aligned_112, backbone=bb)
                for s in samples
            ]
        deg_embs["clean"] = clean_embs
        log.info("[Exp1B]   %s | clean extracted (%d identities)", bb, len(persons))
        for deg in DEGRADATIONS:
            if deg == "clean":
                continue
            for p in persons:
                deg_embs[deg][p] = [
                    embedder.extract_embedding_from_aligned(
                        apply_degradation_112(s.aligned_112, deg, seed=42 + s_idx),
                        backbone=bb,
                    )
                    for s_idx, s in enumerate(dataset[p])
                ]
            log.info("[Exp1B]   %s | %s extracted", bb, deg)

        bb_summary: Dict[str, dict] = {}
        roc_store[bb] = {}

        for deg in DEGRADATIONS:
            fold_records = []
            for fold_idx in range(n_folds):
                gal_vecs = np.stack([clean_embs[p][fold_idx] for p in persons], axis=0)
                probe_vecs = []
                probe_labels = []
                for p_idx, p in enumerate(persons):
                    for s_idx, vec in enumerate(deg_embs[deg][p]):
                        if s_idx == fold_idx:
                            continue
                        probe_vecs.append(vec)
                        probe_labels.append(p_idx)

                probe_mat = np.stack(probe_vecs, axis=0)
                probe_labels_arr = np.array(probe_labels, dtype=np.int32)
                sim_mat = probe_mat @ gal_vecs.T

                preds = np.argmax(sim_mat, axis=1)
                rank1 = float(np.mean(preds == probe_labels_arr))

                mask_gen = np.arange(len(persons))[None, :] == probe_labels_arr[:, None]
                gen_scores = sim_mat[mask_gen]
                imp_scores = sim_mat[~mask_gen]

                y_true = np.concatenate(
                    [np.ones(len(gen_scores), dtype=np.int32), np.zeros(len(imp_scores), dtype=np.int32)]
                )
                y_score = np.concatenate([gen_scores, imp_scores]).astype(np.float32)

                roc_res = _compute_roc_metrics(y_true, y_score)
                y_pred = (y_score >= operating_threshold).astype(np.int32)
                tp = int(np.sum((y_pred == 1) & (y_true == 1)))
                fp = int(np.sum((y_pred == 1) & (y_true == 0)))
                fn = int(np.sum((y_pred == 0) & (y_true == 1)))
                tn = int(np.sum((y_pred == 0) & (y_true == 0)))

                precision = tp / max(1, tp + fp)
                recall = tp / max(1, tp + fn)
                f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                far = fp / max(1, fp + tn)
                frr = fn / max(1, tp + fn)

                fold_records.append(
                    {
                        "fold": fold_idx,
                        "rank1": rank1,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "far_at_op": far,
                        "frr_at_op": frr,
                        "auc": roc_res["auc"],
                        "eer": roc_res["eer"],
                        "tar_at_far_1e2": roc_res["tar_at_far_1e2"],
                        "tar_at_far_1e3": roc_res["tar_at_far_1e3"],
                        "n_genuine": int(len(gen_scores)),
                        "n_impostor": int(len(imp_scores)),
                    }
                )
                if fold_idx == 0 and deg in ("clean", "low_res_32", "blur_sigma4"):
                    roc_store[bb][deg] = _downsample_roc(roc_res["fpr"], roc_res["tpr"])

            agg = {"n_folds": n_folds, "operating_threshold": operating_threshold}
            for metric_key in (
                "rank1",
                "precision",
                "recall",
                "f1",
                "far_at_op",
                "frr_at_op",
                "auc",
                "eer",
                "tar_at_far_1e2",
                "tar_at_far_1e3",
            ):
                vals = [r[metric_key] for r in fold_records]
                agg[f"{metric_key}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{metric_key}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
            agg["n_genuine_per_fold"] = fold_records[0]["n_genuine"]
            agg["n_impostor_per_fold"] = fold_records[0]["n_impostor"]
            agg["folds"] = [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in fold_records]
            bb_summary[deg] = agg

        summary[bb] = bb_summary
        # Free heavy backbone session before loading next backbone to prevent memory paging
        embedder._rec_sessions.clear()
        gc.collect()

    return {
        "n_identities": len(persons),
        "n_folds": n_folds,
        "operating_threshold": operating_threshold,
        "backbones": summary,
        "roc_curves_fold0": roc_store,
    }


# ── Exp 2B: Production Composite FIQA EDC Ablation ────────────────────────────

def run_exp2b_composite_fiqa(
    embedder: FaceEmbedder,
    quality_assessor: FaceQualityAssessor,
    dataset: Dict[str, List[FaceSample]],
    backbone: str = "arcface_r50",
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> dict:
    """Evaluate EDC curves including the exact production QualityTelemetry.combined_quality."""
    persons = sorted(dataset.keys())
    gallery_embs = {
        p: embedder.extract_embedding_from_aligned(dataset[p][0].aligned_112, backbone=backbone)
        for p in persons
    }

    sess, in_name, out_names, color_order, _ = embedder._ensure_backbone_loaded(backbone)
    swap_rb = (color_order == "RGB")

    probe_errors = []
    q_lap = []
    q_norm = []
    q_fiqa = []
    q_composite = []

    conditions = ("clean", "low_res_32", "blur_sigma2", "blur_sigma4", "low_light")
    for p in persons:
        gal = gallery_embs[p]
        for s_idx, s in enumerate(dataset[p][1:], start=1):
            cond = conditions[s_idx % len(conditions)]
            crop = s.aligned_112 if cond == "clean" else apply_degradation_112(s.aligned_112, cond, seed=100 + s_idx)

            blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=swap_rb)
            raw_vec = sess.run(out_names, {in_name: blob})[0].reshape(-1).astype(np.float32)
            raw_norm = float(np.linalg.norm(raw_vec))
            emb = raw_vec / raw_norm if raw_norm > 0 else raw_vec

            sim = float(np.dot(emb, gal))
            probe_errors.append(1.0 if sim < similarity_threshold else 0.0)

            lap_var = compute_sharpness(crop)
            heur_q = compute_face_quality(crop, s.det_score, s.kps, s.bbox, sharpness=lap_var)
            tel = quality_assessor.assess(
                pose_ok=s.pose_ok,
                laplacian_var=lap_var,
                heuristic_quality=heur_q,
                aligned_crop=crop,
                embedding_norm=raw_norm,
            )

            q_lap.append(lap_var)
            q_norm.append(raw_norm)
            q_fiqa.append(tel.fiqa_score if tel.fiqa_score is not None else 0.0)
            q_composite.append(tel.combined_quality)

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
    curves["composite_fiqa"] = _edc_curve(errors_arr, np.array(q_composite, dtype=np.float32), discard_fracs)

    methods = {}
    for name, ys in curves.items():
        area = float(np.trapezoid(ys, discard_fracs))
        methods[name] = {
            "pauc_0_50": round(area, 5),
            "fnmr_at_0pct": round(float(ys[0]), 4),
            "fnmr_at_20pct": round(float(ys[4]), 4),
            "fnmr_at_30pct": round(float(ys[6]), 4),
            "fnmr_at_50pct": round(float(ys[-1]), 4),
            "fnmr_curve": [round(float(v), 4) for v in ys],
        }

    return {
        "backbone": backbone,
        "n_probes": int(len(errors_arr)),
        "threshold": similarity_threshold,
        "discard_fracs": [round(float(f), 2) for f in discard_fracs],
        "methods": methods,
    }


# ── Exp 5B: End-to-End Multi-Face Compute Amortization Benchmark ──────────────

def _build_tiled_sequence(
    dataset: Dict[str, List[FaceSample]],
    n_faces: int,
    n_frames: int = 60,
    width: int = 960,
    height: int = 540,
) -> Tuple[List[np.ndarray], List[str]]:
    """Build deterministic 60-frame 960x540 sequence with N moving real LFW faces."""
    persons = sorted(dataset.keys())[:n_faces]
    tiles = []
    for p in persons:
        img = dataset[p][0].image_bgr
        ih, iw = img.shape[:2]
        # Crop padded LFW image (348x410) slightly tighter so 180x210 face tiles keep crisp context
        y0 = max(0, int(ih * 0.08))
        y1 = min(ih, int(ih * 0.92))
        x0 = max(0, int(iw * 0.08))
        x1 = min(iw, int(iw * 0.92))
        crop = img[y0:y1, x0:x1]
        tile = cv2.resize(crop, (180, 210), interpolation=cv2.INTER_CUBIC)
        tiles.append(tile)

    if n_faces == 1:
        centers = [(480, 270)]
    elif n_faces == 3:
        centers = [(180, 270), (480, 270), (780, 270)]
    elif n_faces == 5:
        centers = [(180, 145), (480, 145), (780, 145), (330, 395), (630, 395)]
    else:
        raise ValueError(f"Unsupported n_faces={n_faces}; expected 1, 3, or 5.")

    frames: List[np.ndarray] = []
    for f_idx in range(n_frames):
        canvas = np.full((height, width, 3), 120, dtype=np.uint8)
        dx = int(round(12.0 * np.sin(2.0 * np.pi * f_idx / float(n_frames))))
        dy = int(round(6.0 * np.cos(2.0 * np.pi * f_idx / float(n_frames))))
        for tile, (cx, cy) in zip(tiles, centers):
            th, tw = tile.shape[:2]
            px = max(0, min(width - tw, cx - tw // 2 + dx))
            py = max(0, min(height - th, cy - th // 2 + dy))
            canvas[py:py + th, px:px + tw] = tile
        frames.append(canvas)
    return frames, persons


def _run_exp5b_worker(
    mode: str,
    n_faces: int,
    dataset_dir: str,
    gallery_npz: Optional[str] = None,
    n_frames: int = 60,
) -> dict:
    """Execute one isolated (mode, N) 60-frame benchmark in a dedicated process for clean Peak RSS."""
    embedder = FaceEmbedder(recognition_backbone="arcface_r50")
    liveness = FaceLivenessDetector(enabled=True)
    quality_assessor = FaceQualityAssessor(enabled=True)

    embedder.warmup()
    liveness.warmup()
    quality_assessor.warmup()

    dataset = load_labeled_samples(
        embedder=embedder,
        dataset_dir=dataset_dir,
        max_identities=n_faces,
        max_per_person=2,
    )
    frames, _ = _build_tiled_sequence(dataset, n_faces=n_faces, n_frames=n_frames)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FaceRAGStore(data_dir=tmpdir, backbone="arcface_r50")
        if gallery_npz and os.path.exists(gallery_npz):
            with np.load(gallery_npz, allow_pickle=False) as npz:
                for p in npz.files:
                    store.add_identity(npz[p].reshape(1, -1), label=p)
        else:
            for p in sorted(dataset.keys()):
                emb = embedder.extract_embedding_from_aligned(dataset[p][0].aligned_112, backbone="arcface_r50")
                store.add_identity(emb.reshape(1, -1), label=p)

        pipeline = FaceRecognitionPipeline(
            embedder=embedder,
            rag_store=store,
            liveness=liveness,
            quality_assessor=quality_assessor,
            data_dir=tmpdir,
        )

        # Keep MiniFASNetV2 ONNX forward pass enabled while avoiding synthetic LFW border spoof rejection
        bench_cfg = {"enable_liveness": True, "liveness_threshold": 0.0}

        # Warm-up 3 frames on a separate session so JIT/ORT caches are primed
        for wf in frames[:3]:
            pipeline.process_frame(wf, session_id="warmup", config=bench_cfg, annotate=False)
        pipeline.close_session("warmup")

        frame_times_ms: List[float] = []
        total_detected = 0
        total_dl_calls = 0
        committed_tracks_final = 0

        if mode == "baseline_a":
            for frame in frames:
                t0 = time.perf_counter()
                face_results = embedder.detect_faces(frame, det_threshold=DETECTION_THRESHOLD)
                total_detected += len(face_results)
                for fr in face_results:
                    if not fr.is_quality:
                        continue
                    total_dl_calls += 1
                    live_res = liveness.check(frame, fr.bbox, threshold=0.0, enabled=True)
                    if not live_res.is_live:
                        continue
                    emb = embedder.extract_embedding(frame, fr)
                    quality_assessor.assess(
                        pose_ok=fr.is_frontal,
                        laplacian_var=fr.sharpness,
                        heuristic_quality=fr.quality_score,
                        aligned_crop=fr.aligned_crop,
                        embedding_norm=fr.embedding_norm,
                    )
                    if emb is not None:
                        store.search(emb, top_k=5)
                frame_times_ms.append((time.perf_counter() - t0) * 1000.0)

        elif mode == "baseline_b":
            tracker = FaceTracker(frame_rate=30)
            for f_idx, frame in enumerate(frames):
                t0 = time.perf_counter()
                face_results = embedder.detect_faces(frame, det_threshold=DETECTION_THRESHOLD)
                fr_by_box = [(fr.bbox, fr) for fr in face_results]
                tracked_faces = tracker.update(face_results)
                total_detected += len(tracked_faces)
                if f_idx % RECOGNITION_EVERY_N_FRAMES == 0:
                    for tf in tracked_faces:
                        if not tf.is_quality:
                            continue
                        total_dl_calls += 1
                        live_res = liveness.check(frame, tf.bbox, threshold=0.0, enabled=True)
                        if not live_res.is_live:
                            continue
                        matched_fr = None
                        for fr_box, fr in fr_by_box:
                            if np.array_equal(tf.bbox, fr_box):
                                matched_fr = fr
                                break
                        emb = embedder.extract_embedding(frame, matched_fr) if matched_fr is not None else None
                        emb_norm = getattr(matched_fr, "embedding_norm", 0.0) if matched_fr is not None else 0.0
                        quality_assessor.assess(
                            pose_ok=tf.is_frontal,
                            laplacian_var=tf.sharpness,
                            heuristic_quality=tf.quality_score,
                            aligned_crop=tf.aligned_crop,
                            embedding_norm=emb_norm,
                        )
                        if emb is not None:
                            store.search(emb, top_k=5)
                frame_times_ms.append((time.perf_counter() - t0) * 1000.0)

        elif mode == "proposed":
            sid = f"proposed_n{n_faces}"
            ctx = pipeline.get_or_create_session(sid)
            for f_idx, frame in enumerate(frames):
                prev_committed = {
                    tid for tid in ctx.recognizer._track_states if ctx.recognizer.is_track_committed(tid)
                }
                t0 = time.perf_counter()
                _, dets, _ = pipeline.process_frame(frame, session_id=sid, config=bench_cfg, annotate=False)
                frame_times_ms.append((time.perf_counter() - t0) * 1000.0)
                total_detected += len(dets)
                if f_idx % RECOGNITION_EVERY_N_FRAMES == 0:
                    for d in dets:
                        if d["is_quality"] and d["track_id"] not in prev_committed:
                            total_dl_calls += 1
            committed_tracks_final = sum(
                1 for tid in ctx.recognizer._track_states if ctx.recognizer.is_track_committed(tid)
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

    cur_rss, peak_rss = get_process_memory_mb()
    stats = _lat_summary(frame_times_ms)
    stats.update(
        {
            "mode": mode,
            "n_faces": n_faces,
            "n_frames": n_frames,
            "mean_faces_detected": round(total_detected / max(1, n_frames), 2),
            "heavy_dl_face_evals": int(total_dl_calls),
            "committed_tracks_final": int(committed_tracks_final),
            "current_rss_mb": cur_rss,
            "peak_rss_mb": peak_rss,
        }
    )
    return stats


def run_exp5b_amortization(
    dataset_dir: str,
    gallery_embs: Dict[str, np.ndarray],
    face_counts: Tuple[int, ...] = (1, 3, 5),
    n_frames: int = 60,
) -> dict:
    """Orchestrate isolated subprocess benchmarks for Baseline A, Baseline B, and Proposed."""
    results: Dict[str, dict] = {}
    modes = ("baseline_a", "baseline_b", "proposed")

    with tempfile.TemporaryDirectory() as gdir:
        gal_path = os.path.join(gdir, "gallery.npz")
        np.savez_compressed(gal_path, **gallery_embs)

        for n_faces in face_counts:
            n_key = f"N={n_faces}"
            results[n_key] = {}
            for mode in modes:
                cmd = [
                    sys.executable,
                    "-m",
                    "research.exp_ieee_extensions",
                    "--exp5b-worker",
                    "--mode",
                    mode,
                    "--n-faces",
                    str(n_faces),
                    "--n-frames",
                    str(n_frames),
                    "--dataset-dir",
                    dataset_dir,
                    "--gallery-npz",
                    gal_path,
                ]
                log.info("[Exp5B] Running %s for N=%d faces (%d frames)...", mode, n_faces, n_frames)
                proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                payload = json.loads(lines[-1])
                results[n_key][mode] = payload

            base_ms = results[n_key]["baseline_a"]["mean_ms"]
            for mode in modes:
                m_ms = results[n_key][mode]["mean_ms"]
                results[n_key][mode]["speedup_vs_baseline_a"] = round(base_ms / max(1e-6, m_ms), 2)

    return {
        "n_frames": n_frames,
        "canvas": "960x540",
        "gallery_size": len(gallery_embs),
        "liveness_note": "enable_liveness=True with liveness_threshold=0.0 so MiniFASNetV2 executes full ONNX forward pass on every call without rejecting synthetic LFW gray-border tiles.",
        "face_counts": list(face_counts),
        "results": results,
    }


# ── Exp 5C: FAISS IndexFlatIP vs NumPy Scaling Benchmark ─────────────────────

def run_exp5c_faiss_scaling(
    gallery_sizes: Tuple[int, ...] = (100, 1000, 10000, 50000),
    dim: int = 512,
    top_k: int = 5,
    n_queries: int = 200,
) -> dict:
    """Compare FAISS IndexFlatIP vs exact NumPy dot-product + argpartition top-K scaling."""
    rng = np.random.default_rng(42)
    q_raw = rng.normal(size=(n_queries, dim)).astype(np.float32)
    q_mat = q_raw / np.linalg.norm(q_raw, axis=1, keepdims=True)

    rows = []
    for n_gal in gallery_sizes:
        g_raw = rng.normal(size=(n_gal, dim)).astype(np.float32)
        g_mat = g_raw / np.linalg.norm(g_raw, axis=1, keepdims=True)
        vec_mem_mb = round((n_gal * dim * 4) / (1024.0 * 1024.0), 3)

        # FAISS IndexFlatIP
        index = faiss.IndexFlatIP(dim)
        t_build0 = time.perf_counter()
        index.add(g_mat)
        faiss_build_ms = round((time.perf_counter() - t_build0) * 1000.0, 2)

        for i in range(10):
            index.search(q_mat[i:i + 1], top_k)

        faiss_times = []
        faiss_top1 = []
        for i in range(n_queries):
            qv = q_mat[i:i + 1]
            t0 = time.perf_counter()
            _, inds = index.search(qv, top_k)
            faiss_times.append((time.perf_counter() - t0) * 1000.0)
            faiss_top1.append(int(inds[0, 0]))

        # NumPy exact cosine + argpartition top-K
        for i in range(10):
            s = g_mat @ q_mat[i]
            ti = np.argpartition(s, -top_k)[-top_k:]
            ti[np.argsort(-s[ti])]

        numpy_times = []
        numpy_top1 = []
        for i in range(n_queries):
            qv = q_mat[i]
            t0 = time.perf_counter()
            scores = g_mat @ qv
            ti = np.argpartition(scores, -top_k)[-top_k:]
            ti = ti[np.argsort(-scores[ti])]
            numpy_times.append((time.perf_counter() - t0) * 1000.0)
            numpy_top1.append(int(ti[0]))

        agreement = float(np.mean(np.array(faiss_top1) == np.array(numpy_top1)))
        f_stats = _lat_summary(faiss_times)
        n_stats = _lat_summary(numpy_times)

        rows.append(
            {
                "n_identities": n_gal,
                "dim": dim,
                "top_k": top_k,
                "n_queries": n_queries,
                "vector_matrix_mb": vec_mem_mb,
                "faiss_build_ms": faiss_build_ms,
                "faiss": f_stats,
                "numpy": n_stats,
                "faiss_speedup_vs_numpy": round(n_stats["mean_ms"] / max(1e-6, f_stats["mean_ms"]), 2),
                "top1_agreement": round(agreement, 4),
            }
        )

    return {"gallery_sizes": list(gallery_sizes), "dim": dim, "top_k": top_k, "n_queries": n_queries, "scaling": rows}


# ── Main Entrypoint ───────────────────────────────────────────────────────────

def run_all_extensions(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    results_dir: str = RESEARCH_RESULTS_DIR,
) -> dict:
    os.makedirs(results_dir, exist_ok=True)
    t_start = time.perf_counter()

    embedder = FaceEmbedder(recognition_backbone="arcface_r50")
    embedder.warmup()
    quality_assessor = FaceQualityAssessor(enabled=True)
    quality_assessor.warmup()

    dataset = load_labeled_samples(embedder=embedder, dataset_dir=dataset_dir)
    if len(dataset) < 2:
        raise RuntimeError(f"Insufficient labeled samples in {dataset_dir}.")
    # Unload detector during offline aligned-crop benchmarks (Exp 1B & Exp 2B) to save RAM
    embedder._detector = None
    gc.collect()

    log.info("[IEEE] Running Exp 1B (3-fold gallery rotation, %d identities)...", len(dataset))
    exp1b = run_exp1b_3fold(embedder, dataset)

    log.info("[IEEE] Running Exp 2B (composite FIQA EDC ablation)...")
    exp2b = run_exp2b_composite_fiqa(embedder, quality_assessor, dataset)

    gallery_embs = {
        p: embedder.extract_embedding_from_aligned(dataset[p][0].aligned_112, backbone="arcface_r50")
        for p in sorted(dataset.keys())
    }
    n_id = len(dataset)
    n_smp = sum(len(v) for v in dataset.values())
    del dataset
    embedder._rec_sessions.clear()
    quality_assessor._session = None
    quality_assessor._loaded = False
    gc.collect()

    log.info("[IEEE] Running Exp 5B (end-to-end 60-frame multi-face amortization)...")
    exp5b = run_exp5b_amortization(dataset_dir=dataset_dir, gallery_embs=gallery_embs)

    log.info("[IEEE] Running Exp 5C (FAISS IndexFlatIP vs NumPy scaling)...")
    exp5c = run_exp5c_faiss_scaling()

    out = {
        "generated_at": time.time(),
        "hardware": {
            "provider": embedder.active_provider,
            "physical_cores": detect_physical_cores(),
        },
        "dataset": {
            "dir": dataset_dir,
            "n_identities": n_id,
            "n_samples": n_smp,
        },
        "exp1b_3fold_classification": exp1b,
        "exp2b_composite_fiqa_edc": exp2b,
        "exp5b_amortization": exp5b,
        "exp5c_faiss_scaling": exp5c,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }

    out_path = os.path.join(results_dir, "metrics_ieee_extensions.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log.info("[IEEE] Saved extended metrics -> %s (%.2fs)", out_path, out["elapsed_sec"])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="IEEE Extended Benchmarks for Face Recognition Lab.")
    parser.add_argument("--dataset-dir", type=str, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--results-dir", type=str, default=RESEARCH_RESULTS_DIR)
    parser.add_argument("--exp5b-worker", action="store_true", help="Internal worker flag for isolated RSS timing.")
    parser.add_argument("--mode", type=str, default="proposed", choices=["baseline_a", "baseline_b", "proposed"])
    parser.add_argument("--n-faces", type=int, default=1)
    parser.add_argument("--n-frames", type=int, default=60)
    parser.add_argument("--gallery-npz", type=str, default=None)
    args = parser.parse_args()

    if args.exp5b_worker:
        res = _run_exp5b_worker(
            mode=args.mode,
            n_faces=args.n_faces,
            dataset_dir=args.dataset_dir,
            gallery_npz=args.gallery_npz,
            n_frames=args.n_frames,
        )
        print(json.dumps(res))
        return 0

    run_all_extensions(dataset_dir=args.dataset_dir, results_dir=args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
