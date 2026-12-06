# Deep Learning Face Detection, Tracking, Anti-Spoofing & Vector-RAG System

Standalone deep learning face recognition and research system built on pure **ONNX Runtime** (no `insightface` Cython build, no Redis, no auth, no CCTV/NVR bloat).

## Architecture & Tech Stack

1. **Detection & Landmarks**: `SCRFD` (`buffalo_l` `det_10g.onnx` or `buffalo_s` `det_500m.onnx`) + 5-point anatomical pose & Laplacian blur gates.
2. **Multi-Object Tracking**: Two-stage Kalman + Hungarian `ByteTrack` (`face_engine/tracker.py`) keeping stable track IDs so heavy recognition & liveness run only on uncommitted tracks.
3. **Anti-Spoofing (PAD)**: `MiniFASNetV2.onnx` (80×80, 2.7× scaled context crop) gating `LIVE` vs `SPOOF` before biometric matching.
4. **Face Quality (FIQA)**: Combined 5-pt pose + Laplacian sharpness + pre-norm embedding L2 magnitude ($\|e\|_2$) + optional `eDifFIQA(T)` neural quality score.
5. **Pluggable Recognition Backbones**: `arcface_r50` (`w600k_r50.onnx`), `arcface_mobile` (`w600k_mbf.onnx`), and `adaface_ir50` (`adaface_ir50.onnx`), all aligned via 5-point Umeyama similarity transform (`112×112`).
6. **Vector-RAG Store**: Local persistent `FAISS IndexFlatIP` (`./data/backbones/<backbone>/`) with quality-weighted multi-sample prototypes, margin checks, and sliding-window temporal consensus.

## 1. Local Setup & Downloading ONNX Models

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download core SCRFD + ArcFace weights (buffalo_l)
python scripts/download_models.py --models core

# Or download all models (buffalo_l, buffalo_s, MiniFASNetV2 liveness, eDifFIQA-T, AdaFace IR-50)
python scripts/download_models.py --models all

# Inspect cached ONNX models, tensor shapes, and active Execution Provider
python scripts/download_models.py --status
```

## 2. Run the Server Locally

```bash
.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. Supports **Browser Webcam** (WebSocket), **Server Camera** (`/dev/video*` or RTSP/HTTP URL), **Video Upload** (sequential zero-drop decoding), **Image & RAG Query**, and the **Research & Metrics** tab.

Environment tuning options:
- `FACE_MODEL_PACK`: `buffalo_l` (default) or `buffalo_s`
- `FACE_DET_SIZE`: `640` (default) or `320` (faster CPU webcam)
- `FACE_RECOGNITION_BACKBONE`: `arcface_r50` | `arcface_mobile` | `adaface_ir50`
- `FACE_ENABLE_LIVENESS`: `true` | `false`
- `FACE_ENABLE_NEURAL_FIQA`: `true` | `false`

## 3. Docker Deployment

```bash
# Pre-populate ./models first (or run download_models.py inside the container)
python scripts/download_models.py --models all

docker compose up --build -d
```

To expose a Linux host webcam inside Docker, uncomment `devices: - /dev/video0:/dev/video0` in `docker-compose.yml`.

## 4. Reproducible Research & Ablation Lab

```bash
pip install -r requirements-research.txt

# Run all 5 experiments on LFW sample dataset (quick mode)
.venv/bin/python -m research.run_experiments --download-sample --quick

# Run specific experiments only
.venv/bin/python -m research.run_experiments --only exp1,exp5
```

Outputs are saved to `research/results/` (`metrics.json`, `RESEARCH_REPORT.md`, and high-DPI plots).
For **Experiment 4 (PAD)**, place bonafide and attack photos under:
- `research/spoof_dataset/live/*.jpg`
- `research/spoof_dataset/print/*.jpg`
- `research/spoof_dataset/replay/*.jpg`

## 5. Run Unit & Integration Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
