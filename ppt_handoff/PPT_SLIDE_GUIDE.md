# PPT Presentation Guide — `face_recognition_rm`

Prepared for **Vineet Das** using verified benchmarks from `EXPERIMENT_RESULTS_SUMMARY.md` and `PROJECT_INTELLIGENCE_DOSSIER.md`.  
All figures referenced below are stored at **300 DPI (Times New Roman)** inside `ppt_handoff/figures/`.

---

## Title Slide Metadata

- **Project Title:** *Track-Decoupled Face Recognition with Anti-Spoofing, Composite Quality Gating, and Multi-Sample Vector Retrieval*
- **Department & University:** Centre for Data Science, Department of Computer Science & Engineering, Institute of Technical Education and Research (ITER), Siksha 'O' Anusandhan (Deemed to be University), Bhubaneswar, Odisha
- **Supervisor:** Sankalpa Bohidar
- **Team Members:**
  1. Pratyush Kumar Sahoo (Regd. No: 2341019044)
  2. Subhankar Das (Regd. No: 2341004098)
  3. Anwesh Pradhan (Regd. No: 2341016361)
  4. Vineet Das (Regd. No: 2341004105)

---

## Recommended 14-Slide Deck Outline

### Slide 1 — Title Slide
- **Key Points:**
  - Present full project title, ITER / Siksha 'O' Anusandhan University affiliation, Supervisor (**Sankalpa Bohidar**), and all 4 team members with registration numbers.
  - Subtitle tag: *Pure-ONNX Runtime · Custom ByteTrack · MiniFASNetV2 PAD · Composite eDifFIQA-T · FAISS IndexFlatIP Vector-RAG*.
  - Highlight deployment footprint: standalone CPU-ready FastAPI + WebSocket engine with zero Cython or Redis dependencies.
- **Visual Asset:** University / Department logo header *(no figure from `ppt_handoff/figures/` required on Title Slide)*.

### Slide 2 — Problem Statement & Motivation
- **Key Points:**
  - **Real-Time CPU Bottleneck:** Running full deep learning (`SCRFD` + `MiniFASNetV2` + `ArcFace R50` + `eDifFIQA-T`) on every frame collapses to **2.57 FPS** (1 face) and **0.95 FPS** (5 faces, `1047.84 ms/frame`) on a 6-core Ryzen 5 5500U CPU.
  - **Corrupted Gallery Drift:** Enrolling blurry, non-frontal, or occluded frames degrades single-shot accuracy (`FNMR = 20.57%` on mixed-degradation probes at cosine threshold `τ = 0.40`).
  - **Presentation Attack Vulnerability:** Unprotected face matchers match printed photos or screen replays directly against the gallery without liveness gating.
  - **Objective:** Build a track-decoupled, spoof-gated, quality-weighted Vector-RAG pipeline achieving **4.35×** higher multi-face throughput without sacrificing recognition accuracy.
- **Visual Asset:** Optional KPI callout cards (`0.95 FPS → 4.15 FPS`, `95% Fewer Heavy DL Calls`, `20.57% → 3.58% FNMR`).

### Slide 3 — Literature Survey & Architectural Taxonomy
- **Key Points:**
  - Contrasts four core biometric design dimensions: **Detection**, **Tracking**, **Spoof & Quality Gating**, and **Embedding & Vector-RAG**.
  - **Detection & Tracking:** Replaces classical Haar/MTCNN + appearance-heavy DeepSORT with anchor-free **SCRFD** (`det_10g`/`det_500m`) and a custom **8-D Kalman + 2-Stage Hungarian ByteTrack** (`0.60 ms/frame`).
  - **Gating & Retrieval:** Combines **MiniFASNetV2** (`1.66 MB`) and **Composite FIQA** (`eDifFIQA-T` + L2 norm + pose/sharpness) with **FAISS `IndexFlatIP`** quality-weighted centroids.
- **Visual Asset (`ppt_handoff/figures/`):** `fig_report_taxonomy.png`

### Slide 4 — Project Schedule & Execution Milestones *(Report/Viva Slide)*
- **Key Points:**
  - 16-week structured semester progression across 8 phases: Literature Survey (`W1–W4`), SCRFD & Umeyama Alignment (`W3–W6`), ByteTrack (`W5–W8`), PAD & FIQA (`W7–W10`), FAISS Vector-RAG (`W9–W12`), FastAPI Dashboard (`W11–W13.5`), Ablation Suite (`W12–W15`), and Paper/Report Writing (`W14–W16.5`).
  - Delivered 40 tracked core/test/UI files, 5 built-in ablation experiments, 4 IEEE extension benchmarks, and 9 publication-grade 300 DPI figures.
- **Visual Asset (`ppt_handoff/figures/`):** `fig_report_gantt.png`

### Slide 5 — End-to-End System Architecture
- **Key Points:**
  - **4 Input Modalities:** Browser Webcam (WebSocket JPEG every `90 ms`), Server Cam/RTSP (`ThreadedCamera` 1-slot LIFO), Video Upload (`SequentialVideoReader` zero-drop FIFO), and Static Image/Batch APIs.
  - **Fast Front-End (Every Frame):** `SCRFD` (`640×640`) + 13-rule 5-point anatomical pose/sharpness gates + 5-point Umeyama `112×112` alignment + Custom ByteTrack.
  - **Decoupled Biometric Core & Local Storage:** Heavy models run only on uncommitted quality tracks every `3rd` frame, backed by per-backbone isolated `FAISS IndexFlatIP` stores (`./data/backbones/<backbone>/`).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_arch_system.png`

### Slide 6 — Proposed Track-Decoupled, Composite FIQA & Vector-RAG Methodology
- **Key Points:**
  - **Track-Commit & Stride Gates:** Committed tracks return cached `RecognitionResult` immediately (`0` heavy DL calls); uncommitted tracks trigger biometric evaluation at `frame_idx % 3 == 0`.
  - **Spoof Gate Before Matching:** `MiniFASNetV2` (`2.7×` context crop, `80×80` BGR) blocks `SPOOF` (`live_score < 0.50`) before embedding extraction or enrollment.
  - **Composite FIQA Scoring:** Weighted fusion `0.55 × eDifFIQA-T + 0.25 × Heuristic + 0.10 × Norm + 0.10 × Pose` weights candidate embeddings in multi-sample prototypes.
  - **Dual Recognition Path:** Commits via 8-frame sliding-window consensus (`≥ 3` votes with margin `≥ 0.02`) or 4-sample quality-weighted centroid fallback (`τ = 0.40`), routing unmatched frontal faces to the pending queue (`sim ≥ 0.38`).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_proposed_flowchart.png`

### Slide 7 — Experimental Setup, Hardware & Dataset Protocol
- **Key Points:**
  - **Hardware & Runtime:** AMD Ryzen 5 5500U (6 physical / 12 logical cores, `2.10 GHz`), `7.33 GiB` RAM, Windows 11, Python `3.13.0`, ONNX Runtime `1.32.0` (`CPUExecutionProvider`, `6` intra-op threads), FAISS-CPU `1.16.1`.
  - **ONNX Models Validated:** `det_10g` (`16.14 MB`), `det_500m` (`2.41 MB`), `w600k_r50` (`166.31 MB`), `w600k_mbf` (`12.99 MB`), `adaface_ir50` (`166.32 MB`), `MiniFASNetV2` (`1.66 MB`), and `ediffiqa_t` (`6.58 MB`).
  - **Expanded LFW Evaluation Pool:** `40` identities (`599` SCRFD-aligned `112×112` faces) yielding `559` genuine and `21,801` impostor pairs per fold across 3-fold gallery rotation (supporting `TAR@FAR=1e-3`).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp5_embedding_geometry.png` *(highlight Panel (a) t-SNE separability: Cosine Silhouette `0.5939`, Intra-Class Cosine `0.6461`, Impostor Margin `0.6626`)*.

### Slide 8 — Exp 1B: 3-Fold Backbone Robustness Under Controlled Degradations
- **Key Points:**
  - **Clean & Mild Shifts:** `ArcFace R50` and `AdaFace IR-50` achieve `99.82 ± 0.00%` Rank-1, `0.9989–0.9998` AUC, and `0.9982` TAR@FAR=1e-3 on clean and `32×32` low-resolution probes.
  - **Severe Gaussian Blur (`σ=4`):** `ArcFace R50` leads at `98.15 ± 0.52%` Rank-1 (`EER = 0.0144`), whereas lightweight `MobileFaceNet` drops to `91.00 ± 0.99%` (`TAR@FAR=1e-3 = 0.7191`).
  - **Lower-Face Occlusion:** `AdaFace IR-50` shows strong occlusion resilience at operating threshold `τ = 0.40`, reaching **F1 = `0.8936 ± 0.0183`** (`Recall = 80.80%`) vs. `ArcFace R50` **F1 = `0.8129`** (`Recall = 68.52%`) with **0.0000 FAR** (`Precision = 1.0000`).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp1_backbones.png`

### Slide 9 — Exp 2B: Production Composite FIQA EDC Ablation
- **Key Points:**
  - Evaluated on `559` mixed clean/degraded `ArcFace R50` probes at operating threshold `τ = 0.40` (initial `FNMR = 20.57%` at `0%` discard).
  - Classical baselines trail neural FIQA: `Random` (`pAUC = 0.1066`, `FNMR@50% = 21.15%`), `Pre-Norm ||e||₂` (`pAUC = 0.0651`, `8.96%`), and `Laplacian Variance` (`pAUC = 0.0511`, `7.17%`).
  - **Proposed Composite FIQA** achieves `pAUC = 0.0453` (closely matching pure `eDifFIQA-T` at `0.0451`) and delivers the lowest error at 50% discard (**`FNMR = 3.58%`**, a **5.75× reduction**).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp2_fiqa_edc.png`

### Slide 10 — Exp 3: Multi-Sample Prototype Modes & Temporal Consensus
- **Key Points:**
  - **Corrupted Gallery Resilience:** Injecting a severe `blur_sigma4` sample into multi-shot enrollment shows **`quality_weighted_centroid`** improves cosine margin over `exemplar_max` and `mean_centroid` (`0.5592` vs. `0.5092`/`0.5337` at 3-shot; **`0.6013`** vs. `0.5278`/`0.5899` at 5-shot).
  - **Temporal Consensus Stability:** Sliding-window voting (`3` votes) locks genuine tracks in **`3.05 frames`** with **`0.00%` FAR** and **`0.000` ID flips/track** across 38 enrolled vs. 2 unknown test tracks.
  - **Safety Fallback:** Setting `votes = 5` smoothly falls back to the 4-sample candidate prototype path (`4.00 frames` time-to-lock).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp3_rag_consensus.png`

### Slide 11 — Exp 5 & 5B: Stage Latency & Multi-Face Compute Amortization
- **Key Points:**
  - **Stage Profile:** `SCRFD` (`236.98 ms`) and `ArcFace R50` (`223.37 ms`) account for **93.1%** of an uncommitted frame (`494.28 ms`), while `ByteTrack` (`0.60 ms`), `5-Pt Align` (`0.96 ms`), and `FAISS` (`0.32 ms`) add `< 2 ms`.
  - **End-to-End 60-Frame CPU Benchmark (`960×540`):** For `N = 5` concurrent faces, **Proposed** boosts throughput from **`0.95 FPS`** (Baseline A) and **`2.04 FPS`** (Baseline B) to **`4.15 FPS`** (**`4.35×` speedup**).
  - **Compute & Memory Efficiency:** Cuts heavy biometric DL calls by **95.0%** (`15` vs. `300` for `N = 5`; `3` vs. `60` for `N = 1`) with identical peak RSS (`615.42 MB` vs. `615.81 MB`).
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp5_latency_amortization.png`

### Slide 12 — Exp 5C: Embedding Geometry & FAISS Scaling Analysis
- **Key Points:**
  - **Discriminative Space:** 512-d `ArcFace R50` embeddings separate 40 LFW identities cleanly (`Silhouette = 0.5939`, `Impostor Margin = 0.6626`).
  - **FAISS vs. NumPy Retrieval:** `FAISS IndexFlatIP` achieves **2.00×–2.82× speedup** over NumPy for local galleries (`0.02 ms` at `N=100`, `0.11 ms` at `N=1,000`) with `1.0000` top-1 exact agreement.
  - **Scale Crossover:** Reaches parity at `N = 10,000` (`1.60 ms`), while BLAS-parallelized NumPy leads at `N = 50,000` (`7.79 ms` vs. `21.48 ms`), motivating `IndexIVFFlat`/`HNSW` for city-scale deployments.
- **Visual Asset (`ppt_handoff/figures/`):** `fig_exp5_embedding_geometry.png`

### Slide 13 — Live System & Anti-Spoofing Demo Slot
- **Key Points:**
  - **Interactive FastAPI UI:** Live demonstration of Browser Webcam (`WebSocket`), Video Upload (`FIFO`), Single Image Top-K Vector-RAG query, runtime backbone hot-swapping, and 1-click Pending Unknown enrollment.
  - **Anti-Spoof Demonstration:** Live webcam vs. mobile-screen replay / printed-photo attack showing real-time `MiniFASNetV2` `[SPOOF]` red bounding-box blocking before FAISS lookup.
  - **Benchmark Honesty Note:** Offline Experiment 4 (`APCER/BPCER/ACER`) skipped because `research/spoof_dataset/` was not bundled; live webcam PAD is demonstrated interactively (and quantitative PAD evaluation is queued on CASIA-FASD / CelebA-Spoof).
- **Visual Asset:** Live FastAPI Dashboard capture / screen recording *(with optional inset of `fig_proposed_flowchart.png` spoof-gate branch)*.

### Slide 14 — Conclusion & Future Work
- **Key Points:**
  - **Contributions Delivered:** Pure-ONNX decoupled pipeline achieving **4.35×** CPU throughput speedup (`95%` heavy DL reduction), **5.75×** FNMR reduction via Composite FIQA, and **0.6013** 5-shot cosine margin via quality-weighted FAISS prototypes.
  - **Future Work — Detection & Tracking Benchmarks:** Add quantitative MOTA/IDF1/IDSW evaluation on real multi-person surveillance clips (ChokePoint / COX) and compare SCRFD against YuNet / YOLOv8-Face.
  - **Future Work — PAD & Large-Scale Indexing:** Evaluate `MiniFASNetV2` on CelebA-Spoof / OULU-NPU (`APCER/BPCER/ACER`) and benchmark `FAISS IndexIVFFlat`/`HNSW` beyond `50,000` identities.
- **Visual Asset:** Summary impact table or mini side-by-side highlight of `fig_exp2_fiqa_edc.png` & `fig_exp5_latency_amortization.png`.

---

## Appendix — Bonus Diagnostic Plots (`ppt_handoff/extra_plots/`)

In addition to the 9 primary 300 DPI IEEE figures in `ppt_handoff/figures/`, `ppt_handoff/extra_plots/` contains **7 supplementary plots** produced directly by `research/run_experiments.py` (`40` LFW identities, `599` aligned faces) for backup or viva Q&A slides:

| Bonus Plot (`ppt_handoff/extra_plots/`) | What It Shows | Suggested Backup Slide Use |
|---|---|---|
| `exp1_score_distributions.png` | Genuine vs. Impostor cosine similarity histograms with EER threshold lines for `arcface_r50`, `arcface_mobile`, and `adaface_ir50` | Viva Q&A on why `τ = 0.40` achieves `0.0000` FAR across `21,801` impostor pairs. |
| `exp1_roc_curves.png` | Clean-condition ROC curves comparing all 3 backbones | Supporting clean verification accuracy (`AUC = 0.9992–0.9997`). |
| `exp1_degradation_rank1.png` | Single-split Fold-0 grouped Rank-1 bar chart across all 6 degradations | Cross-check alongside 3-fold `fig_exp1_backbones.png`. |
| `exp2_fiqa_edc.png` | Built-in 4-signal EDC curve (`random`, `laplacian_blur`, `embedding_l2_norm`, `ediffiqa_t`) | Baseline EDC before adding `composite_fiqa`. |
| `exp3_rag_consensus.png` | Built-in Rank-1 & Time-to-Lock/FAR bar chart | Companion to `fig_exp3_rag_consensus.png` showing Rank-1 parity (`99.75%–99.82%`). |
| `exp5_latency_breakdown.png` | Per-stage horizontal latency chart with `4.21 FPS` steady tracked callout | Quick backup reference for stage-level profiling. |
| `exp5_tsne_clusters.png` | Built-in t-SNE projection labeled with sample identities | Supplementary qualitative cluster check. |

