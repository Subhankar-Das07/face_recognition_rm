# Deep Learning Face Recognition & Vector-RAG — Experimental Report

**Generated:** 2026-12-07 14:40:27  
**Dataset:** 40 identities, 599 aligned samples  
**Hardware:** CPUExecutionProvider (6 physical cores)

---

## 1. Backbone & Degradation Robustness Benchmark

| Backbone | Condition | Rank-1 | ROC-AUC | EER | TAR@FAR=1e-2 |
|---|---|---:|---:|---:|---:|
| `arcface_r50` | `clean` | 99.8% | 0.9997 | 0.0010 | 0.9982 |
| `arcface_r50` | `low_res_32` | 99.8% | 0.9997 | 0.0015 | 0.9982 |
| `arcface_r50` | `blur_sigma2` | 99.8% | 0.9998 | 0.0013 | 0.9982 |
| `arcface_r50` | `blur_sigma4` | 97.9% | 0.9989 | 0.0178 | 0.9696 |
| `arcface_r50` | `low_light` | 99.8% | 0.9999 | 0.0011 | 0.9982 |
| `arcface_r50` | `occlusion` | 99.3% | 0.9992 | 0.0068 | 0.9946 |
| `arcface_mobile` | `clean` | 99.6% | 0.9994 | 0.0039 | 0.9982 |
| `arcface_mobile` | `low_res_32` | 98.8% | 0.9993 | 0.0123 | 0.9857 |
| `arcface_mobile` | `blur_sigma2` | 98.8% | 0.9993 | 0.0129 | 0.9857 |
| `arcface_mobile` | `blur_sigma4` | 90.5% | 0.9923 | 0.0397 | 0.9016 |
| `arcface_mobile` | `low_light` | 99.1% | 0.9994 | 0.0108 | 0.9893 |
| `arcface_mobile` | `occlusion` | 95.7% | 0.9962 | 0.0267 | 0.9499 |
| `adaface_ir50` | `clean` | 99.8% | 0.9992 | 0.0012 | 0.9982 |
| `adaface_ir50` | `low_res_32` | 99.8% | 0.9994 | 0.0013 | 0.9982 |
| `adaface_ir50` | `blur_sigma2` | 99.6% | 0.9997 | 0.0011 | 0.9982 |
| `adaface_ir50` | `blur_sigma4` | 96.4% | 0.9965 | 0.0277 | 0.9624 |
| `adaface_ir50` | `low_light` | 99.8% | 0.9996 | 0.0011 | 0.9982 |
| `adaface_ir50` | `occlusion` | 99.1% | 0.9990 | 0.0075 | 0.9964 |

![ROC Curves](exp1_roc_curves.png)
![Degradation Rank-1](exp1_degradation_rank1.png)
![Score Distributions](exp1_score_distributions.png)

## 2. Face Image Quality Assessment (FIQA) — EDC Ablation

| Quality Signal | pAUC (0–50%) | FNMR @ 0% | FNMR @ 30% | FNMR @ 50% |
|---|---:|---:|---:|---:|
| `random` | 0.10661 | 20.57% | 21.74% | 21.15% |
| `laplacian_blur` | 0.05108 | 20.57% | 7.16% | 7.17% |
| `embedding_l2_norm` | 0.06510 | 20.57% | 11.76% | 8.96% |
| `ediffiqa_t` | 0.04510 | 20.57% | 5.88% | 3.94% |

![EDC Curves](exp2_fiqa_edc.png)

## 3. Multi-Sample Prototype & Temporal Consensus Ablation

| Shot Count | Retrieval Mode | Rank-1 | Mean Cosine Margin |
|---|---|---:|---:|
| `1-shot` | `exemplar_max` | 99.8% | 0.4767 |
| `1-shot` | `mean_centroid` | 99.8% | 0.4767 |
| `1-shot` | `quality_weighted_centroid` | 99.8% | 0.4767 |
| `3-shot` | `exemplar_max` | 99.8% | 0.5092 |
| `3-shot` | `mean_centroid` | 99.8% | 0.5337 |
| `3-shot` | `quality_weighted_centroid` | 99.8% | 0.5592 |
| `5-shot` | `exemplar_max` | 99.8% | 0.5278 |
| `5-shot` | `mean_centroid` | 99.8% | 0.5899 |
| `5-shot` | `quality_weighted_centroid` | 99.8% | 0.6013 |

| Consensus Votes | Time-to-Lock (frames) | False Accept Rate | ID Flips/Track |
|---|---:|---:|---:|
| 1 | 1.05 | 0.00% | 0.000 |
| 3 | 3.05 | 0.00% | 0.000 |
| 5 | 4.00 | 0.00% | 0.000 |

![RAG & Consensus Ablation](exp3_rag_consensus.png)

## 4. Presentation Attack Detection (PAD) Benchmark

*Skipped:* Populate 'C:\Users\hp\.gemini\antigravity\scratch\face_recognition_rm_research\face_recognition_rm_sandbox\research\spoof_dataset/live/*.jpg' and 'C:\Users\hp\.gemini\antigravity\scratch\face_recognition_rm_research\face_recognition_rm_sandbox\research\spoof_dataset/print/*.jpg' or 'C:\Users\hp\.gemini\antigravity\scratch\face_recognition_rm_research\face_recognition_rm_sandbox\research\spoof_dataset/replay/*.jpg' to run PAD (APCER/BPCER/ACER) evaluation.

## 5. Embedding Geometry & Per-Stage Latency

- **Projection:** t-SNE | **Silhouette Score:** 0.5939 | **Mean Intra-Class Cosine:** 0.6461 | **Mean Impostor Margin:** 0.6626
- **Uncommitted Frame (Full DL):** 494.28 ms (2.02 FPS) | **Steady Tracked Frame (SCRFD+ByteTrack):** 237.58 ms (4.21 FPS)

| Pipeline Stage | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| SCRFD Detection | 236.98 | 215.33 | 360.94 |
| ByteTrack | 0.60 | 0.47 | 1.01 |
| 5-Pt Align | 0.96 | 0.58 | 2.04 |
| FIQA (eDifFIQA-T) | 19.05 | 17.01 | 38.11 |
| MiniFASNetV2 | 13.00 | 12.60 | 19.69 |
| Backbone (arcface_r50) | 223.37 | 203.00 | 323.34 |
| FAISS Search | 0.32 | 0.26 | 0.51 |

![t-SNE Clusters](exp5_tsne_clusters.png)
![Latency Breakdown](exp5_latency_breakdown.png)
