# PPT & Research Handoff Bundle (`ppt_handoff/`)

Welcome **Vineet**! Everything you need to build the project PPT (and verify every figure, formula, and benchmark table) is organized inside this folder on branch `pratyush/research-results-ppt`, alongside the complete `face_recognition_rm` codebase.

---

## Folder Contents

| Path | What's Inside |
|---|---|
| `PPT_SLIDE_GUIDE.md` | Slide-by-slide 14-slide outline with exact title-slide metadata, verified bullet numbers, primary figure mapping, and bonus plots appendix. |
| `figures/` | **9 publication-grade 300 DPI Times New Roman PNGs** (`fig_arch_system.png`, `fig_proposed_flowchart.png`, `fig_exp1_backbones.png`, `fig_exp2_fiqa_edc.png`, `fig_exp3_rag_consensus.png`, `fig_exp5_latency_amortization.png`, `fig_exp5_embedding_geometry.png`, `fig_report_gantt.png`, `fig_report_taxonomy.png`). |
| `extra_plots/` | **7 supplementary diagnostic PNGs** (`exp1_degradation_rank1.png`, `exp1_roc_curves.png`, `exp1_score_distributions.png`, `exp2_fiqa_edc.png`, `exp3_rag_consensus.png`, `exp5_latency_breakdown.png`, `exp5_tsne_clusters.png`) generated directly by the built-in research runner (`research/run_experiments.py`). |
| `metrics/` | Raw machine-verified JSON/Markdown outputs: `metrics.json`, `metrics_ieee_extensions.json`, and `RESEARCH_REPORT.md`. |
| `EXPERIMENT_RESULTS_SUMMARY.md` | Clean consolidated reference tables (hardware specs, ONNX model sizes, 3-fold CV, composite FIQA EDC, 60-frame multi-face CPU speedup, FAISS scaling) ready for slides and paper writing. |
| `PROJECT_INTELLIGENCE_DOSSIER.md` | Deep technical dossier covering codebase architecture, exact mathematical equations with file/line citations, hyperparameters, gap audit, and Appendix A code excerpt. |

---

## Why Weights & Raw Datasets Are Not Committed (and How to Run Locally)

Large binary ONNX model weights (`models/` includes `w600k_r50.onnx` at `166.31 MB` and `adaface_ir50.onnx` at `166.32 MB`), virtual environments (`.venv/`), and the 600-image LFW subset (`research/dataset/`) are excluded via `.gitignore` to stay cleanly under **GitHub's 100 MB per-file push limit**.

If you ever want to run the live FastAPI web app + webcam demo yourself after installing `requirements.txt`:

```bash
python scripts/download_models.py --models all
uvicorn app:app --port 8000
```

Then open `http://localhost:8000` in your browser.
