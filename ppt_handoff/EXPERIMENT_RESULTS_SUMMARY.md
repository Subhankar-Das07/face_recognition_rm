# Experiment Results Summary: `face_recognition_rm`

> **Workspace Root:** `C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research`  
> **Repository Sandbox:** `C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox` (`main` @ `b84442d`, core engine unmodified, nothing committed/pushed)  
> **Experiment Date:** 2026-12-07  
> **Sources:** [metrics.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics.json), [metrics_ieee_extensions.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics_ieee_extensions.json), [RESEARCH_REPORT.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/RESEARCH_REPORT.md)

---

## 1. Host Hardware, Environment & Software Versions

### 1.1 Host Hardware Specifications
| Component | Observed Specification |
|---|---|
| **Operating System** | `Windows-11-10.0.26300-SP0` (`AMD64`) |
| **Processor (CPU)** | `AMD Ryzen 5 5500U with Radeon Graphics` (`6` physical cores, `12` logical processors, `2096 MHz` nominal / `2100 MHz` max clock) |
| **Physical RAM** | `7.33 GiB` total physical memory (`~0.73 GiB` free before experiment launch) |
| **GPU / Display Adapter** | `AMD Radeon(TM) Graphics` (integrated graphics; no CUDA GPU present) |
| **ONNX Runtime Providers** | Available: `['AzureExecutionProvider', 'CPUExecutionProvider']`; Active: `CPUExecutionProvider` (`intra_op_num_threads = 6`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`) |

### 1.2 Isolated Virtual Environment Package Versions (`.venv`)
| Package | Installed Version | Package | Installed Version |
|---|---:|---|---:|
| `Python` | `3.13.0` | `onnx` | `1.23.2` |
| `onnxruntime` | `1.32.0` | `matplotlib` | `3.11.2` |
| `faiss-cpu` | `1.16.1` | `fastapi` | `0.165.2` |
| `opencv-python-headless` | `5.1.0.95` | `uvicorn` | `0.55.0` |
| `numpy` | `2.5.5` | `pydantic` | `2.14.4` |
| `scipy` | `1.18.1` | `Pillow` | `13.0.0` |
| `scikit-learn` | `1.9.1` | `websockets` / `httpx` | `17.4` / `0.29.0` |

---

## 2. Downloaded ONNX Model Weights & Tensor Metadata

All weights were downloaded and validated via [download_models.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/scripts/download_models.py) (`--models all`) into `face_recognition_rm_sandbox/models/`:

| Pipeline Role | Model File (under `models/`) | Disk Size (MB) | SHA-256 Prefix | Input Tensor Shape | Output Shape / Notes |
|---|---|---:|---|---|---|
| **Detector (Default)** | `buffalo_l/det_10g.onnx` | `16.14` | `5838f7fe053675b1` | `input.1: [1, 3, ?, ?]` | 9 FPN tensors (scores, bboxes, 5-pt kps) |
| **Detector (Lightweight)** | `buffalo_s/det_500m.onnx` | `2.41` | `5e4447f50245bbd7` | `input.1: [1, 3, ?, ?]` | 9 FPN tensors (scores, bboxes, 5-pt kps) |
| **Backbone (Default)** | `buffalo_l/w600k_r50.onnx` | `166.31` | `4c06341c33c2ca1f` | `input.1: ['None', 3, 112, 112]` | `683: [1, 512]` (RGB) |
| **Backbone (Mobile)** | `buffalo_s/w600k_mbf.onnx` | `12.99` | `9cc6e4a75f0e2bf0` | `input.1: ['None', 3, 112, 112]` | `516: [1, 512]` (RGB) |
| **Backbone (Adaptive)** | `adaface/adaface_ir50.onnx` | `166.32` | `a3c1b24e4271c985` | `input: ['batch', 3, 112, 112]` | `embedding: ['batch', 512]` (BGR) |
| **Anti-Spoof (PAD)** | `liveness/MiniFASNetV2.onnx` | `1.66` | `b32929adc2d9c34b` | `input: ['batch_size', 3, 80, 80]` | `output: ['batch_size', 3]` (`[print, live, replay]`) |
| **Neural FIQA** | `fiqa/ediffiqa_t.onnx` | `6.58` | `7f394fec7404788d` | `input: ['batch', 3, 112, 112]` | `quality: ['batch', 1]` |

*(Auxiliary files extracted inside `buffalo_l` and `buffalo_s` zips—`1k3d68.onnx` `136.95 MB`, `2d106det.onnx` `4.80 MB`, `genderage.onnx` `1.26 MB`—are unused by `face_engine`.)*

---

## 3. Dataset Statistics & Experimental Setup

* **Expanded LFW Subset (`research/dataset/`):** Exported via `ensure_lfw_sample_dataset(min_faces_per_person=10, max_identities=40, max_per_person=15)`.
  * **Total Exported:** `40` identities, `600` images (`348x410` padded JPEGs).
  * **SCRFD-Aligned Faces:** `599` faces (`39` identities × `15` images + `Serena_Williams` × `14` images).
  * **Pairwise Verification Counts per Fold (Exp 1 / Exp 1B):** `559` genuine pairs and `21,801` impostor pairs (`40` clean gallery references × `559` probes; supports `FAR = 1e-3` at `~21.8` false accepts).
* **Presentation Attack Dataset (`research/spoof_dataset/`):** **Not present** (`live=0, print=0, replay=0`); Experiment 4 (`exp4_liveness`) cleanly reported `status: "skipped"`.

---

## 4. Quantitative Experimental Results

### 4.1 Experiment 1 (Built-In Single-Split Fold 0) — Backbone & Degradation Robustness

Source: [metrics.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics.json) (`n_genuine=559`, `n_impostor=21,801`).

| Backbone | Condition | Rank-1 (%) | ROC-AUC | EER | Opt. Thresh | TAR@FAR=1e-2 | TAR@FAR=1e-3 | Genuine Mean | Impostor Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arcface_r50` | `clean` | 99.82 | 0.9997 | 0.0010 | 0.2561 | 0.9982 | 0.9982 | 0.6449 | 0.0124 |
| `arcface_r50` | `low_res_32` | 99.82 | 0.9997 | 0.0015 | 0.2100 | 0.9982 | 0.9964 | 0.5518 | 0.0115 |
| `arcface_r50` | `blur_sigma2` | 99.82 | 0.9998 | 0.0013 | 0.2153 | 0.9982 | 0.9982 | 0.5541 | 0.0109 |
| `arcface_r50` | `blur_sigma4` | 97.85 | 0.9989 | 0.0178 | 0.1387 | 0.9696 | 0.9231 | 0.3354 | 0.0136 |
| `arcface_r50` | `low_light` | 99.82 | 0.9999 | 0.0011 | 0.2421 | 0.9982 | 0.9982 | 0.6003 | 0.0102 |
| `arcface_r50` | `occlusion` | 99.28 | 0.9992 | 0.0068 | 0.1685 | 0.9946 | 0.9821 | 0.4454 | 0.0138 |
| `arcface_mobile` | `clean` | 99.64 | 0.9994 | 0.0039 | 0.2328 | 0.9982 | 0.9857 | 0.5887 | 0.0356 |
| `arcface_mobile` | `low_res_32` | 98.75 | 0.9993 | 0.0123 | 0.1945 | 0.9857 | 0.9624 | 0.5007 | 0.0313 |
| `arcface_mobile` | `blur_sigma2` | 98.75 | 0.9993 | 0.0129 | 0.1907 | 0.9857 | 0.9606 | 0.4960 | 0.0309 |
| `arcface_mobile` | `blur_sigma4` | 90.52 | 0.9923 | 0.0397 | 0.1516 | 0.9016 | 0.7245 | 0.3037 | 0.0334 |
| `arcface_mobile` | `low_light` | 99.11 | 0.9994 | 0.0108 | 0.1966 | 0.9893 | 0.9785 | 0.5461 | 0.0282 |
| `arcface_mobile` | `occlusion` | 95.71 | 0.9962 | 0.0267 | 0.1708 | 0.9499 | 0.8784 | 0.3893 | 0.0328 |
| `adaface_ir50` | `clean` | 99.82 | 0.9992 | 0.0012 | 0.2248 | 0.9982 | 0.9982 | 0.6540 | 0.0105 |
| `adaface_ir50` | `low_res_32` | 99.82 | 0.9994 | 0.0013 | 0.2247 | 0.9982 | 0.9982 | 0.5731 | 0.0119 |
| `adaface_ir50` | `blur_sigma2` | 99.64 | 0.9997 | 0.0011 | 0.2350 | 0.9982 | 0.9982 | 0.5677 | 0.0114 |
| `adaface_ir50` | `blur_sigma4` | 96.42 | 0.9965 | 0.0277 | 0.1199 | 0.9624 | 0.9106 | 0.3236 | 0.0077 |
| `adaface_ir50` | `low_light` | 99.82 | 0.9996 | 0.0011 | 0.2287 | 0.9982 | 0.9982 | 0.6090 | 0.0070 |
| `adaface_ir50` | `occlusion` | 99.11 | 0.9990 | 0.0075 | 0.1611 | 0.9964 | 0.9750 | 0.4895 | 0.0107 |

### 4.2 Experiment 1B (IEEE Extension) — 3-Fold Gallery Rotation & Classification Metrics at $\tau = 0.40$

Source: [metrics_ieee_extensions.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics_ieee_extensions.json) (gallery rotated across sample indices `{0, 1, 2}`; `559` genuine and `21,801` impostor pairs per fold). Across all 18 `(backbone, condition)` combinations at operating threshold $\tau = 0.40$, pairwise **Precision = 1.0000 ± 0.0000** and **FAR = 0.0000 ± 0.0000** (zero false accepts across 65,403 impostor comparisons per condition).

| Backbone | Condition | Rank-1 (%) | Recall / TAR@0.40 | F1-Score@0.40 | FRR@0.40 | ROC-AUC | EER | TAR@FAR=1e-2 | TAR@FAR=1e-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arcface_r50` | `clean` | 99.82 ± 0.00 | 0.9779 ± 0.0183 | 0.9888 ± 0.0094 | 0.0221 ± 0.0183 | 0.9995 ± 0.0002 | 0.0009 ± 0.0001 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `arcface_r50` | `low_res_32` | 99.82 ± 0.00 | 0.9362 ± 0.0161 | 0.9670 ± 0.0086 | 0.0638 ± 0.0161 | 0.9998 ± 0.0001 | 0.0013 ± 0.0003 | 0.9982 ± 0.0000 | 0.9976 ± 0.0010 |
| `arcface_r50` | `blur_sigma2` | 99.88 ± 0.10 | 0.9326 ± 0.0166 | 0.9651 ± 0.0089 | 0.0674 ± 0.0166 | 0.9998 ± 0.0000 | 0.0012 ± 0.0002 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `arcface_r50` | `blur_sigma4` | 98.15 ± 0.52 | 0.2469 ± 0.0202 | 0.3957 ± 0.0262 | 0.7531 ± 0.0202 | 0.9989 ± 0.0001 | 0.0144 ± 0.0034 | 0.9809 ± 0.0102 | 0.9344 ± 0.0099 |
| `arcface_r50` | `low_light` | 99.82 ± 0.00 | 0.9577 ± 0.0145 | 0.9783 ± 0.0076 | 0.0423 ± 0.0145 | 0.9997 ± 0.0002 | 0.0012 ± 0.0004 | 0.9982 ± 0.0000 | 0.9976 ± 0.0010 |
| `arcface_r50` | `occlusion` | 99.46 ± 0.31 | 0.6852 ± 0.0318 | 0.8129 ± 0.0226 | 0.3148 ± 0.0318 | 0.9990 ± 0.0003 | 0.0071 ± 0.0007 | 0.9934 ± 0.0020 | 0.9833 ± 0.0037 |
| `arcface_mobile` | `clean` | 99.76 ± 0.10 | 0.9487 ± 0.0088 | 0.9737 ± 0.0046 | 0.0513 ± 0.0088 | 0.9995 ± 0.0002 | 0.0029 ± 0.0013 | 0.9982 ± 0.0000 | 0.9922 ± 0.0057 |
| `arcface_mobile` | `low_res_32` | 99.34 ± 0.52 | 0.8372 ± 0.0242 | 0.9113 ± 0.0144 | 0.1628 ± 0.0242 | 0.9995 ± 0.0003 | 0.0078 ± 0.0040 | 0.9928 ± 0.0062 | 0.9773 ± 0.0130 |
| `arcface_mobile` | `blur_sigma2` | 99.28 ± 0.47 | 0.8235 ± 0.0198 | 0.9031 ± 0.0119 | 0.1765 ± 0.0198 | 0.9995 ± 0.0003 | 0.0096 ± 0.0029 | 0.9910 ± 0.0047 | 0.9761 ± 0.0136 |
| `arcface_mobile` | `blur_sigma4` | 91.00 ± 0.99 | 0.1199 ± 0.0237 | 0.2135 ± 0.0374 | 0.8801 ± 0.0237 | 0.9934 ± 0.0015 | 0.0382 ± 0.0023 | 0.9088 ± 0.0124 | 0.7191 ± 0.0064 |
| `arcface_mobile` | `low_light` | 99.46 ± 0.31 | 0.8843 ± 0.0055 | 0.9386 ± 0.0031 | 0.1157 ± 0.0055 | 0.9993 ± 0.0003 | 0.0060 ± 0.0042 | 0.9934 ± 0.0037 | 0.9881 ± 0.0085 |
| `arcface_mobile` | `occlusion` | 96.36 ± 0.58 | 0.4502 ± 0.0207 | 0.6207 ± 0.0197 | 0.5498 ± 0.0207 | 0.9965 ± 0.0007 | 0.0269 ± 0.0037 | 0.9577 ± 0.0081 | 0.8849 ± 0.0072 |
| `adaface_ir50` | `clean` | 99.82 ± 0.00 | 0.9773 ± 0.0160 | 0.9885 ± 0.0082 | 0.0227 ± 0.0160 | 0.9989 ± 0.0002 | 0.0010 ± 0.0002 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `adaface_ir50` | `low_res_32` | 99.82 ± 0.00 | 0.9392 ± 0.0143 | 0.9686 ± 0.0076 | 0.0608 ± 0.0143 | 0.9991 ± 0.0003 | 0.0011 ± 0.0002 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `adaface_ir50` | `blur_sigma2` | 99.76 ± 0.10 | 0.9368 ± 0.0180 | 0.9673 ± 0.0096 | 0.0632 ± 0.0180 | 0.9993 ± 0.0004 | 0.0011 ± 0.0001 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `adaface_ir50` | `blur_sigma4` | 97.50 ± 1.07 | 0.2159 ± 0.0261 | 0.3546 ± 0.0350 | 0.7841 ± 0.0261 | 0.9981 ± 0.0014 | 0.0173 ± 0.0090 | 0.9779 ± 0.0135 | 0.9177 ± 0.0082 |
| `adaface_ir50` | `low_light` | 99.82 ± 0.00 | 0.9577 ± 0.0027 | 0.9784 ± 0.0014 | 0.0423 ± 0.0027 | 0.9993 ± 0.0003 | 0.0011 ± 0.0001 | 0.9982 ± 0.0000 | 0.9982 ± 0.0000 |
| `adaface_ir50` | `occlusion` | 99.58 ± 0.41 | **0.8080 ± 0.0301** | **0.8936 ± 0.0183** | **0.1920 ± 0.0301** | 0.9989 ± 0.0002 | **0.0047 ± 0.0025** | **0.9970 ± 0.0010** | **0.9875 ± 0.0108** |

**Key Insight:** Under severe lower-face `occlusion`, `adaface_ir50` delivers `+0.0807` higher F1-Score (`0.8936` vs. `0.8129`) and `+12.28%` higher Recall (`0.8080` vs. `0.6852`) than `arcface_r50` at the production threshold $\tau=0.40$, whereas `arcface_r50` leads slightly under severe Gaussian blur (`blur_sigma4`: `98.15%` Rank-1, `0.0144` EER).

### 4.3 Experiment 2 & 2B — Production Composite FIQA EDC Ablation (`arcface_r50`, $\tau = 0.40$, 559 Probes)

Source: [metrics_ieee_extensions.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics_ieee_extensions.json) (matches [metrics.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics.json) exactly for the first 4 signals and adds `composite_fiqa`).

| Quality Signal | pAUC (0–50%) | FNMR @ 0% | FNMR @ 20% | FNMR @ 30% | FNMR @ 50% |
|---|---:|---:|---:|---:|---:|
| `random` | `0.10661` | 20.57% | 21.48% | 21.74% | 21.15% |
| `embedding_l2_norm` ($\|\mathbf{e}\|_2$) | `0.06510` | 20.57% | 13.87% | 11.76% | 8.96% |
| `laplacian_blur` ($\text{Var}(\nabla^2 I)$) | `0.05108` | 20.57% | 8.05% | 7.16% | 7.17% |
| `ediffiqa_t` (Neural FIQA) | **`0.04510`** | 20.57% | **7.83%** | **5.88%** | 3.94% |
| **`composite_fiqa` (Production Fusion)** | `0.04529` | 20.57% | 8.05% | 6.14% | **3.58%** |

**Key Insight:** `composite_fiqa` reduces FNMR from `20.57%` to `3.58%` at 50% discard (a **5.75× error reduction** vs. un-gated probes and **57.5% lower pAUC** than random discard), closely matching pure `ediffiqa_t` while incorporating anatomical pose and sharpness constraints.

### 4.4 Experiment 3 — Multi-Sample RAG Prototype Modes & Temporal Consensus

Source: [metrics.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics.json) (one `blur_sigma4` corrupted sample injected at index 1 per enrolled identity).

#### Part A: Retrieval Modes Across Shot Counts (`arcface_r50`)
| Shot Count | Retrieval Mode | Rank-1 (%) | Mean Cosine Margin | Probes Evaluated |
|---|---|---:|---:|---:|
| `1-shot` | `exemplar_max` | 99.82 | 0.4767 | 559 |
| `1-shot` | `mean_centroid` | 99.82 | 0.4767 | 559 |
| `1-shot` | `quality_weighted_centroid` | 99.82 | 0.4767 | 559 |
| `3-shot` | `exemplar_max` | 99.79 | 0.5092 | 479 |
| `3-shot` | `mean_centroid` | 99.79 | 0.5337 | 479 |
| `3-shot` | **`quality_weighted_centroid`** | **99.79** | **0.5592** | 479 |
| `5-shot` | `exemplar_max` | 99.75 | 0.5278 | 399 |
| `5-shot` | `mean_centroid` | 99.75 | 0.5899 | 399 |
| `5-shot` | **`quality_weighted_centroid`** | **99.75** | **0.6013** | 399 |

#### Part B: Sliding-Window Temporal Consensus (`38` enrolled vs `2` unknown identities, $\tau = 0.35$)
| `CONSENSUS_MIN_VOTES` | Mean Time-to-Lock (frames) | Impostor FAR (%) | ID Flips / Track |
|---:|---:|---:|---:|
| `1` | 1.05 | 0.00 | 0.000 |
| `3` (Default) | 3.05 | 0.00 | 0.000 |
| `5` *(hits `CANDIDATE_MIN_EMBEDDINGS=4` fallback)* | 4.00 | 0.00 | 0.000 |

*(Note: Under `votes_5`, tracks commit at `4.00` frames via `FaceRecognizer`'s 4-sample candidate prototype fallback before 5 single-frame votes accumulate.)*

### 4.5 Experiment 4 — Presentation Attack Detection (PAD)

| Status | Reason | Counts Found |
|---|---|---|
| `skipped` | `research/spoof_dataset/{live,print,replay}/*.jpg` absent in repository | `live: 0`, `print: 0`, `replay: 0` |

### 4.6 Experiment 5 — Embedding Geometry & Per-Stage ONNX Latency

Source: [metrics.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics.json) (`arcface_r50`, `40` identities, `599` faces; latency profiled on `[410, 348, 3]` image over `25` iterations after `2` warmups).

* **Embedding Cluster Geometry:** Projection = `t-SNE`, **Cosine Silhouette Score = `0.5939`**, **Mean Intra-Class Cosine = `0.6461`**, **Mean Nearest-Impostor Margin = `0.6626`**.

| Pipeline Stage | Mean (ms) | P50 (ms) | P95 (ms) | Share of Uncommitted Frame |
|---|---:|---:|---:|---:|
| `SCRFD Detection` (`det_10g`, `640x640`) | 236.98 | 215.33 | 360.94 | 47.94% |
| `ByteTrack` (Kalman + Hungarian) | 0.60 | 0.47 | 1.01 | 0.12% |
| `5-Pt Align` (Umeyama `112x112`) | 0.96 | 0.58 | 2.04 | 0.19% |
| `FIQA (eDifFIQA-T)` | 19.05 | 17.01 | 38.11 | 3.85% |
| `MiniFASNetV2` (PAD `80x80`) | 13.00 | 12.60 | 19.69 | 2.63% |
| `Backbone (arcface_r50)` | 223.37 | 203.00 | 323.34 | 45.19% |
| `FAISS Search` (`IndexFlatIP`, 40 IDs) | 0.32 | 0.26 | 0.51 | 0.06% |
| **Uncommitted Frame (Full DL)** | **494.28** (`2.02 FPS`) | — | — | **100.0%** |
| **Steady Tracked Frame (SCRFD + ByteTrack)** | **237.58** (`4.21 FPS`) | — | — | **48.07%** |

### 4.7 Experiment 5B (IEEE Extension) — End-to-End 60-Frame Multi-Face Compute Amortization

Source: [metrics_ieee_extensions.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics_ieee_extensions.json) (60-frame `960x540` moving face sequences, 40-identity FAISS gallery, isolated subprocesses; `enable_liveness=True`, `liveness_threshold=0.0` so `MiniFASNetV2` executes full inference on every evaluation without aborting on synthetic LFW border padding).

| Face Count ($N$) | Configuration | Mean ± Std (ms/fr) | P50 (ms) | P95 (ms) | Effective FPS | Speedup vs. Baseline A | Heavy DL Face Evals | Committed Tracks | Peak RSS (MB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | **Baseline A** (Frame-by-Frame) | 389.81 ± 45.85 | 372.69 | 458.98 | 2.57 | `1.00×` | 60 | 0 | 610.34 |
| `1` | **Baseline B** (Track + Stride-3) | 242.90 ± 67.97 | 204.56 | 351.09 | 4.12 | `1.60×` | 20 | 0 | 611.63 |
| `1` | **Proposed** (+ Commit Cache) | **199.80 ± 34.59** | **192.01** | **248.03** | **5.00** | **`1.95×`** | **3** (-95%) | 1 | 610.96 |
| `3` | **Baseline A** (Frame-by-Frame) | 699.21 ± 44.70 | 685.11 | 794.83 | 1.43 | `1.00×` | 180 | 0 | 613.27 |
| `3` | **Baseline B** (Track + Stride-3) | 365.93 ± 228.33 | 214.28 | 711.39 | 2.73 | `1.91×` | 60 | 0 | 613.48 |
| `3` | **Proposed** (+ Commit Cache) | **221.55 ± 112.58** | **192.54** | **276.09** | **4.51** | **`3.16×`** | **9** (-95%) | 3 | 613.99 |
| `5` | **Baseline A** (Frame-by-Frame) | 1047.84 ± 83.79 | 1020.05 | 1196.97 | 0.95 | `1.00×` | 300 | 0 | 615.81 |
| `5` | **Baseline B** (Track + Stride-3) | 489.70 ± 397.86 | 221.27 | 1113.78 | 2.04 | `2.14×` | 100 | 0 | 616.06 |
| `5` | **Proposed** (+ Commit Cache) | **240.95 ± 179.08** | **197.15** | **273.09** | **4.15** | **`4.35×`** | **15** (-95%) | 5 | 615.42 |

**Key Insight:** At $N = 5$ concurrent faces, **Proposed** achieves **`4.35×` end-to-end speedup** (`4.15 FPS` vs. `0.95 FPS`), cutting heavy biometric network evaluations by **95.0%** (`15` vs. `300`) and reducing P95 frame latency by **77.2%** (`273.09 ms` vs. `1196.97 ms`) with zero memory overhead (`615.42 MB` vs. `615.81 MB`).

### 4.8 Experiment 5C (IEEE Extension) — FAISS `IndexFlatIP` vs. NumPy Scaling Benchmark

Source: [metrics_ieee_extensions.json](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/results/metrics_ieee_extensions.json) (`dim=512`, `top_k=5`, `n_queries=200`). Top-1 exact agreement = `1.0000` across all gallery sizes.

| Gallery Size ($N$) | Matrix Size (MB) | FAISS Build (ms) | FAISS Mean ± Std (ms) | FAISS P95 (ms) | NumPy Mean ± Std (ms) | NumPy P95 (ms) | FAISS Speedup vs. NumPy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `100` | 0.195 | 1.00 | **0.02 ± 0.01** | 0.03 | 0.04 ± 0.01 | 0.06 | `2.00×` |
| `1,000` | 1.953 | 0.77 | **0.11 ± 0.01** | 0.13 | 0.31 ± 0.04 | 0.39 | `2.82×` |
| `10,000` | 19.531 | 7.93 | 1.60 ± 0.08 | 1.73 | 1.60 ± 0.13 | 1.76 | `1.00×` |
| `50,000` | 97.656 | 29.96 | 21.48 ± 4.55 | 29.97 | **7.79 ± 0.72** | 9.26 | `0.36×` |

**Key Insight:** `FAISS IndexFlatIP` outperforms NumPy (`2.00×–2.82×`) for target local galleries ($N \le 1{,}000$), reaches parity at $N = 10{,}000$ (`1.60 ms`), and is overtaken by multi-threaded BLAS `gemv` at $N = 50{,}000$ (`21.48 ms` vs. `7.79 ms`), motivating approximate `IndexIVFFlat`/`IndexHNSWFlat` indexing for city-scale deployments ($> 10^4$ identities).

---

## 5. Publication-Grade 300 DPI Figures (`research/ieee_figures/`)

Generated via [generate_ieee_figures.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/generate_ieee_figures.py) (300 DPI, Times New Roman, colorblind-safe IEEE palette):

| Figure File | Purpose & Panels | Suggested Caption Summary |
|---|---|---|
| [fig_arch_system.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_arch_system.png) | Overall system block diagram | Decoupled pure-ONNX Runtime pipeline separating frame-rate SCRFD + ByteTrack from commit-cached PAD, backbone, FIQA, and FAISS RAG. |
| [fig_proposed_flowchart.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_proposed_flowchart.png) | Detailed algorithm decision flowchart | Track-gated classification, quality/stride gates, MiniFASNetV2 spoof blocking, 3-vote sliding consensus, 4-sample prototype fallback, and pending routing. |
| [fig_exp1_backbones.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_exp1_backbones.png) | `(a)` 3-Fold Rank-1 bars; `(b)` Log-FAR ROC curves | Cross-backbone robustness under controlled degradations (`ArcFace R50`, `MobileFaceNet`, `AdaFace IR-50`) and severe degradation ROC at `FAR = 1e-3`. |
| [fig_exp2_fiqa_edc.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_exp2_fiqa_edc.png) | FIQA EDC ablation (`0–50%` discard) | FNMR reduction across discard fractions comparing Random, Laplacian Variance, Pre-Norm L2, `eDifFIQA-T`, and Proposed Composite FIQA (`pAUC=0.0453`). |
| [fig_exp3_rag_consensus.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_exp3_rag_consensus.png) | `(a)` Shot retrieval margin & Rank-1; `(b)` Consensus FAR vs. lock time | Advantage of `quality_weighted_centroid` (`+0.0735` margin over `exemplar_max` at 5-shot) and temporal vote trade-offs (`1`, `3`, `5` votes). |
| [fig_exp5_latency_amortization.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_exp5_latency_amortization.png) | `(a)` 7-stage ONNX latency; `(b)` End-to-end multi-face FPS | Stage-wise CPU latency profile (`494.28 ms` uncommitted vs. `237.58 ms` steady tracked) and `1.95×–4.35×` throughput speedup across $N=1,3,5$ faces. |
| [fig_exp5_embedding_geometry.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_exp5_embedding_geometry.png) | `(a)` 512-d t-SNE clusters; `(b)` FAISS vs. NumPy scaling | 40-identity LFW embedding separability (`Silhouette=0.5939`, `Margin=0.6626`) and top-5 query latency from $N=10^2$ to $5 \times 10^4$. |
| [fig_report_gantt.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_report_gantt.png) | Project execution Gantt chart | 16-week semester schedule across survey, core ONNX engine, tracking, PAD/FIQA, Vector-RAG, dashboard, benchmarking, and paper drafting. |
| [fig_report_taxonomy.png](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/ieee_figures/fig_report_taxonomy.png) | Architectural taxonomy diagram | Four-pillar design taxonomy contrasting classical/alternative approaches against the components selected in `face_recognition_rm`. |
