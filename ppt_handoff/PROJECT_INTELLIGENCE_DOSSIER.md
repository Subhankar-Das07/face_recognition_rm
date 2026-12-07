# Project Intelligence Dossier: `face_recognition_rm`

> **Source Repository:** `https://github.com/Subhankar-Das07/face_recognition_rm`  
> **Local Read-Only Sandbox:** `C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox`  
> **Commit Inspected:** `b84442da9db2e46e836cdc14ae9e117b509384e9` (`main`, `Sun Dec 6 20:58:04 2026 +0530`, Author: Subhankar Das — single initial commit, 40 files, working tree clean)  
> **Inspection Policy:** Strictly read-only inspection across all 40 tracked files. No scripts, downloads, or training runs were executed; all unobserved runtime metrics, `.gitignore`d weights, and `.gitignore`d datasets are explicitly marked `[NOT FOUND IN REPO]`.

---

## 1. Project Overview & Problem Solved

### 1.1 Exact System Goal
`face_recognition_rm` is a **standalone, locally persistent, pure-ONNX-Runtime deep learning face recognition, anti-spoofing, quality-aware Vector-RAG, and ablation-research platform** ([README.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/README.md#L1-L13), [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L1-L10)). It addresses four practical bottlenecks in real-time video face recognition:

1. **Zero-Bloat Portable Deployment:** Eliminates `insightface` Cython compilation, Redis, authentication layers, and heavy NVR/CCTV frameworks by executing all neural models directly through `onnxruntime` (`SCRFD`, `ArcFace`/`AdaFace`, `MiniFASNetV2`, `eDifFIQA-T`) and persisting vectors locally via `FAISS IndexFlatIP` + compressed NumPy archives ([README.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/README.md#L3-L12)).
2. **Track-Decoupled Compute Amortization:** Decouples fast frame-level detection and Kalman/Hungarian multi-object tracking (`SCRFD` + custom `ByteTrack`) from expensive biometric stages (anti-spoofing, embedding extraction, neural FIQA, FAISS lookup), executing heavy recognition only on uncommitted, quality-passing tracks at a configurable frame stride (`RECOGNITION_EVERY_N_FRAMES = 3`) and caching committed track identities ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L4-L13), [pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L196-L270)).
3. **Spoof & Quality Gating Prior to Matching:** Gates out presentation attacks (`MiniFASNetV2` print/replay classifier), blurry/tiny/non-frontal crops (Laplacian variance + 13-rule 5-point anatomical geometry check), and low-quality samples (`eDifFIQA-T` + pre-norm L2 magnitude) before gallery matching or unknown enrollment ([liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/liveness.py#L1-L9), [quality.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/quality.py#L1-L6), [recognizer.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/recognizer.py#L98-L102)).
4. **Quality-Weighted Multi-Sample Vector-RAG + Research Harness:** Maintains backbone-isolated local FAISS vector stores with quality-weighted centroid prototypes, sliding-window temporal consensus, human-in-the-loop pending unknown queues, and a 5-experiment reproducible research suite ([rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L1-L11), [run_experiments.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/run_experiments.py#L1-L7)).

### 1.2 Input Modalities Supported

| Modality | Entry Point / Transport | Frame Acquisition Semantics | Code Reference |
|---|---|---|---|
| **Browser Webcam** | WebSocket `/ws/detect/{session_id}` (binary JPEG `q=0.8`, `90 ms` polling gated by `webcamSending`; JSON config messages) | Client `<video>` (`ideal 960x540`, `facingMode: "user"`) drawn to hidden `<canvas>`, decoded server-side via `cv2.imdecode` | [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L480-L543), [app.js](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/static/app.js#L197-L273) |
| **Server Camera & Live Streams** | `GET /api/cameras`, `POST /api/streams/connect`, `GET /api/streams/{stream_id}/feed` | Supports integer index (`0`), `/dev/video*` nodes, `rtsp://`, `http://`, `https://`. Uses `ThreadedCamera` with 1-slot `LifoQueue` (`CAP_PROP_BUFFERSIZE=1`) to drop stale frames | [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L187-L295), [video_source.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/video_source.py#L28-L100), [video_source.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/video_source.py#L194-L235) |
| **Uploaded Video Files** | `POST /api/videos/upload`, `GET /api/videos/{video_id}/stream` | Allowed extensions: `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`. Uses `SequentialVideoReader` with bounded FIFO `Queue(maxsize=16)` for zero-drop deterministic sequential decoding | [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L59), [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L328-L436), [video_source.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/video_source.py#L103-L162) |
| **Single Static Image** | `POST /api/detect/image`, `POST /api/identities/enroll`, `POST /api/identities/{person_id}/add-photo` | Uploaded image bytes decoded via `cv2.imdecode(..., cv2.IMREAD_COLOR)` | [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L440-L476), [app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L568-L620) |
| **Offline Batch Image Datasets** | CLI `python -m research.run_experiments` / `POST /api/research/refresh` | Labeled directories `<person>/*.{jpg,jpeg,png,webp,bmp}` (or auto-exported LFW subset) and `research/spoof_dataset/{live,print,replay}/*` | [dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L21-L165), [exp_liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_liveness.py#L36-L63) |

### 1.3 Output Behavior
* **Live Streams & Videos (`process_frame` / `run_on_video`):**
  * Assigns every detected face to one of five finite-state labels (`status`): `recognised` (green `(72, 199, 116)` BGR), `scanning` (cyan/blue `(240, 173, 78)`), `unknown` (orange `(0, 145, 255)`), `spoof` (red `(68, 68, 239)`), or `low_quality` (gray `(130, 130, 130)`) ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L79-L83), [pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L579-L588)).
  * **Server Cam / Video Feeds:** Streams MJPEG (`multipart/x-mixed-replace; boundary=frame`, JPEG `q=85`) with rendered bounding boxes, `#track_id`, label, match `%`, `[LIVE]`/`[SPOOF]`, `Q:x.xx`, 5-point landmarks, and a top-left HUD bar ([app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L283-L294), [pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L515-L615)).
  * **Browser Webcam WebSocket:** Sends JSON `{detections, event, proc_ms, stats}` with normalized coordinates (`bbox_norm`, `kps_norm`); client renders overlays on `<canvas id="webcam-overlay">` ([app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L532-L539), [app.js](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/static/app.js#L275-L334)).
  * **Session Events & Unknown Queue:** Emits a `recognised` event when a track commits within `0.6 s` ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L274-L286)), pushes it to a 50-item session deque (`GET /api/sessions/{session_id}/events`), and routes unidentified frontal live faces either to auto-enrollment (`auto_enroll=True`) or the persistent pending queue (`auto_enroll=False`) ([recognizer.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/recognizer.py#L167-L197)).
* **Single Image Query (`analyze_image`):** Returns a base64-encoded annotated JPEG (`q=90`) alongside per-face JSON containing `bbox`, `det_score`, `quality` telemetry, `liveness` telemetry (including print/replay probabilities), `is_quality`, `is_frontal`, `status`, `label`, `person_id`, `confidence`, and `rag_matches` (Top-K gallery hits with `role`, `notes`, `sample_count`, `appearances`, `thumbnail_url`) ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L358-L448), [rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L482-L501)).
* **Persistent Storage & Research Artifacts:** Persists per-backbone Vector-RAG files (`identities.json`, `embeddings.npz`, `weights.npz`, `faces.faiss`, `crops/`, `pending/`) under `./data/backbones/<backbone>/` ([rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L4-L11), [rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L87-L96)), and writes `research/results/metrics.json`, `research/results/RESEARCH_REPORT.md`, and PNG charts ([report.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/report.py#L13-L137)).

---

## 2. End-to-End Architecture & Data Flow

The system implements **two execution paths** sharing common ONNX inference and FAISS storage modules: (A) the **Tracked Video/Stream Pipeline** (`process_frame`), and (B) the **Stateless Single-Image Pipeline** (`analyze_image`).

### 2.1 High-Level Block Diagram & Flowchart

```mermaid
flowchart TD
    A["Input Source: Webcam WS / ThreadedCamera LIFO / SequentialVideoReader FIFO"] --> B["Stage 1: SCRFD Detector (det_10g / det_500m, letterbox 640x640, NMS)"]
    B --> C["Stage 2: Quality Gates + 5-Pt Umeyama Alignment (112x112 BGR)"]
    C --> D["Stage 3: Custom ByteTrack (8-D Kalman + 2-Stage Hungarian IoU)"]
    D --> E{"Track Committed?"}
    E -- "Yes" --> F["Return Cached RecognitionResult (Zero Heavy DL)"]
    E -- "No" --> G{"is_quality == True?"}
    G -- "No" --> H["Emit status = low_quality"]
    G -- "Yes" --> I{"do_rec? (frame_idx % 3 == 0 or low_fps)"}
    I -- "No" --> J["Return last_result or status = scanning"]
    I -- "Yes" --> K["Stage 4: Anti-Spoofing (MiniFASNetV2, 2.7x crop 80x80)"]
    K --> L{"live_score >= 0.50?"}
    L -- "No" --> M["Emit status = spoof (Block Embedding & Enrollment)"]
    L -- "Yes" --> N["Stage 5: Recognition Backbone (ArcFace R50 / MBF / AdaFace IR-50 -> 512-d)"]
    N --> O["Stage 6: FIQA Telemetry (eDifFIQA-T + Pre-Norm L2 + Pose/Blur)"]
    O --> P["Buffer (emb, crop, combined_quality) in Tracker (cap 10)"]
    P --> Q["Stage 7: FAISS IndexFlatIP Search + Margin Check + 8-Frame Sliding Consensus"]
    Q --> R{"Consensus >= 3 votes?"}
    R -- "Yes" --> S["Commit Track + Record Appearance -> status = recognised"]
    R -- "No" --> T{"Candidate Buffer >= 4?"}
    T -- "No" --> U["Emit status = scanning (k/4)"]
    T -- "Yes" --> V["Compute Quality-Weighted Prototype -> FAISS Search"]
    V --> W{"Best Cosine >= 0.40?"}
    W -- "Yes" --> S
    W -- "No" --> X{"auto_enroll and is_frontal?"}
    X -- "Yes" --> Y["Auto-Enroll New Identity + Commit Track"]
    X -- "No" --> Z{"is_frontal?"}
    Z -- "Yes" --> AA["Match/Queue in Pending Unknowns (thresh=0.38) -> status = unknown"]
    Z -- "No" --> AB["Emit status = unknown (Non-Frontal)"]
```

### 2.2 Step-by-Step Video Pipeline Walkthrough (`FaceRecognitionPipeline.process_frame`)

1. **Frame Acquisition & Delivery ([video_source.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/video_source.py#L28-L197), [pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L450-L494)):**
   * Live cameras/RTSP/HTTP use `ThreadedCamera` (`LifoQueue(maxsize=1)`), ensuring minimal lag; uploaded files use `SequentialVideoReader` (`Queue(maxsize=16)`), delivering frames `0..N-1` without drops and pacing offline playback by `frame_delay = max(0.0, 1.0 / min(fps, 30.0) * 0.5)` ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L472)).
2. **Preprocessing & SCRFD Face Detection ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L155-L242), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L375-L426)):**
   * Resizes the BGR frame preserving aspect ratio into the top-left corner of a zero-padded `DET_SIZE x DET_SIZE` (`640x640` default) canvas, converts to RGB, scales via `(x - 127.5) / 128.0`, runs `SCRFDDetector` ONNX inference (`thresh=0.48`), decodes FPN bounding boxes and 5-point landmarks (`LE, RE, Nose, LM, RM`), rescales back by `1/det_scale`, and applies greedy IoU NMS (`0.40`).
3. **Quality Gating & 5-Point Similarity Alignment ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L94-L103), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L400-L425)):**
   * Extracts safe BGR crop, computes Laplacian variance (`sharpness`), evaluates 13-rule 5-point anatomical geometry (`is_frontal`), computes heuristic quality (`quality_score`), sets `is_quality = (w >= 24 and h >= 24 and sharpness >= 20.0 and quality_score >= 0.35)`, and warps the face to `112x112` BGR using `cv2.estimateAffinePartial2D(..., cv2.LMEDS)`. **Embeddings are NOT extracted at this step** ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L170)).
4. **Kalman + Hungarian ByteTrack Association ([tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L125-L205)):**
   * Advances 8-D Kalman filters for all tracks, splits detections into high (`>= 0.40`) and low (`[0.15, 0.40)`) confidence tiers, runs Stage 1 Hungarian matching against active+lost tracks (`min_iou = 0.25`) and Stage 2 matching of low-confidence detections against remaining active tracks (`min_iou = 0.25`), spawns new tracks for unmatched high-confidence detections, and prunes tracks lost for `> 30` frames.
5. **Decoupled Heavy Biometric Execution ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L196-L295)):**
   * Skips all heavy models for committed tracks (`is_track_committed`) and non-quality detections (`not tf.is_quality`).
   * On active recognition strides (`frame_idx % 3 == 0` or `low_fps_mode=True`):
     1. **Anti-Spoof Gate:** Crops `2.7x` context (`80x80` BGR) and runs `MiniFASNetV2`. If `live_score < 0.50`, marks `spoof` and halts before embedding/FAISS.
     2. **Embedding Extraction:** Runs active backbone (`arcface_r50`, `arcface_mobile`, or `adaface_ir50`) on the `112x112` aligned crop, yielding a 512-d L2-normalized vector + pre-norm L2 magnitude (`embedding_norm`).
     3. **FIQA Assessment & Buffering:** Runs optional `eDifFIQA-T` (`112x112` RGB `[-1, 1]`), fuses neural FIQA, heuristic quality, embedding norm, and pose into `combined_quality`, and appends `(emb, crop, combined_quality)` to the track's candidate buffer (max 10).
     4. **FAISS RAG & Temporal Consensus:** Queries `IndexFlatIP`, verifies top-1 score (`>= 0.40`) and top-1-vs-top-2 margin (`>= 0.02`), records votes in an 8-frame sliding window (`>= 3` votes to commit), and falls back to a quality-weighted centroid prototype search once `4` candidate samples accumulate. Unmatched frontal faces route to auto-enroll or the pending unknown queue (`threshold=0.38`).
6. **Post-Processing & Annotation ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L296-L356), [pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L515-L615)):**
   * Serializes detection/telemetry JSON, emits fresh commit events (`committed_at` delta `< 0.6 s`), and renders OpenCV overlays when `annotate=True`.

### 2.3 Single-Image Pipeline Differences (`analyze_image` & `_enroll_from_bgr`)
* **`analyze_image` ([pipeline.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L358-L448)):** Bypasses ByteTrack, frame stride, and temporal voting. Calls `embedder.get_faces(..., extract_embeddings=True)` *first* (extracting embeddings for all `is_quality` faces), then evaluates `liveness.check()` and `quality_assessor.assess()`, and blocks `rag_store.rag_retrieve(top_k=5)` if `not live_res.is_live`. Note the stage ordering difference compared to `process_frame`: in `analyze_image`, embedding extraction executes *before* liveness checking, whereas in `process_frame`, liveness executes *before* embedding extraction.
* **`_enroll_from_bgr` ([app.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/app.py#L746-L784)):** Selects the highest-`quality_score` face (`is_quality` preferred, falling back to any face with a non-null embedding), scores `combined_quality` via `quality_assessor.assess()`, and inserts the vector + crop + quality weight into `FaceRAGStore.add_identity()`.

---

## 3. Models, Algorithms & Exact Math Used

### 3.1 Pretrained Models Summary

| Role | Model Name / Pack | ONNX File(s) | Input Tensor Shape & Color | Preprocessing Normalization | Output / Dimension | Code Reference |
|---|---|---|---|---|---|---|
| **Face Detector & 5-pt Landmarks** | SCRFD (`buffalo_l` / `buffalo_s`) | `det_10g.onnx`, `det_500m.onnx` (fallback `det_2.5g.onnx`) | `(1, 3, H, W)` (`640x640` or `320x320`), **RGB** | `(I - 127.5) / 128.0` (letterbox zero-pad top-left) | 6, 9, 10, or 15 tensors (FPN scores, bbox deltas, 5-pt kps) | [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L106-L242), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L307-L325) |
| **Recognition Backbone 1 (Default)** | ArcFace ResNet-50 (`buffalo_l`) | `w600k_r50.onnx` | `(1, 3, 112, 112)`, **RGB** | `(I - 127.5) / 127.5` | `512`-d vector | [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L58-L62), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L461-L475) |
| **Recognition Backbone 2** | ArcFace MobileFaceNet (`buffalo_s`) | `w600k_mbf.onnx` | `(1, 3, 112, 112)`, **RGB** | `(I - 127.5) / 127.5` | `512`-d vector | [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L63-L67) |
| **Recognition Backbone 3** | AdaFace IR-50 (MS1MV2) | `adaface_ir50.onnx` | `(1, 3, 112, 112)`, **BGR** | `(I - 127.5) / 127.5` | `512`-d vector | [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L68-L72) |
| **Anti-Spoofing / PAD** | Silent-Face `MiniFASNetV2` | `MiniFASNetV2.onnx` | `(1, 3, 80, 80)` (dynamic check), **BGR** | `2.7x` context crop, raw float32 `[0..255]` | 3 logits `[print/bg, live, replay]` (or 2-class) | [liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/liveness.py#L39-L197) |
| **Neural Face Quality (FIQA)** | `eDifFIQA(T)` | `ediffiqa_t.onnx` | `(1, 3, 112, 112)`, **RGB** | `(I / 255.0 - 0.5) / 0.5` (`[-1, 1]`) | Scalar quality clipped to `[0.0, 1.0]` | [quality.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/quality.py#L94-L111) |

### 3.2 Exact Mathematical Formulations & Custom Logic

#### A. SCRFD Anchor Decoding & Greedy NMS ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L143-L242), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L495-L518))
* **Letterbox scaling:** Given frame $(H, W)$ and target $(W_{\text{in}}, H_{\text{in}})$, compute $s_{\text{det}} = H_{\text{new}} / H$ where $H_{\text{new}}, W_{\text{new}}$ preserve aspect ratio within $(W_{\text{in}}, H_{\text{in}})$.
* **FPN decoding:** For each stride $s \in [8, 16, 32]$ (`fmc=3`, 2 anchors/cell) or $s \in [8, 16, 32, 64, 128]$ (`fmc=5`, 1 anchor/cell), anchor center $(a_x, a_y) = (c_x \cdot s, c_y \cdot s)$. For scores $\ge \tau_{\text{det}}$ (`0.48`), predicted distances $\mathbf{d} \cdot s$ and keypoint offsets $\mathbf{p} \cdot s$ decode to:
  $$x_1 = \frac{a_x - d_0 s}{s_{\text{det}}}, \quad y_1 = \frac{a_y - d_1 s}{s_{\text{det}}}, \quad x_2 = \frac{a_x + d_2 s}{s_{\text{det}}}, \quad y_2 = \frac{a_y + d_3 s}{s_{\text{det}}}$$
  $$k_{j,x} = \frac{a_x + p_{2j} s}{s_{\text{det}}}, \quad k_{j,y} = \frac{a_y + p_{2j+1} s}{s_{\text{det}}}, \quad j \in \{0,\dots,4\}$$
* **Greedy NMS (`_nms`):** Areas use pixel-inclusive bounds $A = \max(0, x_2 - x_1 + 1) \cdot \max(0, y_2 - y_1 + 1)$; $\text{IoU} = I / (A_i + A_j - I + 10^{-6})$, suppressing boxes with $\text{IoU} > 0.40$.

#### B. 5-Point Umeyama Similarity Alignment ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L46-L55), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L94-L103))
Maps detected 5-point landmarks `kps` onto the canonical `112x112` `ARCFACE_DST_112` template (`[38.2946, 51.6963]`, `[73.5318, 51.5014]`, `[56.0252, 71.7366]`, `[41.5493, 92.3655]`, `[70.7299, 92.2041]`) via 4-DOF partial affine transformation (scale, rotation, translation; zero shear) computed using `cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.LMEDS)` and `cv2.warpAffine`. Falls back to `cv2.resize` if estimation returns `None`.

#### C. Classical Sharpness, 13-Rule Anatomical Pose Gate & Heuristic Quality ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L521-L619))
* **Laplacian Blur Sharpness (`compute_sharpness`):** $\text{LapVar} = \text{Var}(\nabla^2 I_{\text{gray}})$ via `cv2.Laplacian(gray, cv2.CV_64F).var()`. Gate: $\text{LapVar} \ge 20.0$.
* **Anatomical Pose Gate (`is_frontal_face`, lines 521–589):** Let landmarks be left eye $(l_{ex}, l_{ey})$, right eye $(r_{ex}, r_{ey})$, nose $(n_x, n_y)$, left mouth $(l_{mx}, l_{my})$, right mouth $(r_{mx}, r_{my})$, eye span $\Delta x_e = r_{ex} - l_{ex}$, $\bar{y}_e = \frac{l_{ey}+r_{ey}}{2}$, $\bar{y}_m = \frac{l_{my}+r_{my}}{2}$, and bbox $(x_1, y_1, x_2, y_2)$ with width $w$ and height $h$. A face passes iff all rules hold:
  1. $\Delta x_e \ge 6.0$ px
  2. Aspect ratio $0.55 \le w/h \le 1.40$
  3. Normalized eye y: $(l_{ey}-y_1)/h, (r_{ey}-y_1)/h \in [0.08, 0.65]$
  4. Normalized nose: $(n_x-x_1)/w \in [0.18, 0.82]$, $(n_y-y_1)/h \in [0.22, 0.80]$
  5. Normalized mouth y: $(l_{my}-y_1)/h, (r_{my}-y_1)/h \in [0.48, 0.98]$
  6. Interocular ratio: $\Delta x_e / w \ge 0.18$
  7. Vertical face span: $(\bar{y}_m - \bar{y}_e)/h \ge 0.20$
  8. Nose-mouth span: $(\bar{y}_m - n_y)/h \ge 0.10$
  9. Strict vertical ordering: $\bar{y}_e < n_y < \bar{y}_m$, with $n_y - \bar{y}_e > 2.0$ and $\bar{y}_m - n_y > 2.0$
  10. Roll ratio: $|r_{ey} - l_{ey}| / \Delta x_e \le 0.40$
  11. Yaw asymmetry: $|n_x - \frac{l_{ex}+r_{ex}}{2}| / \Delta x_e \le 0.45$
  12. Pitch ratio: $0.30 \le (n_y - \bar{y}_e) / (\bar{y}_m - n_y) \le 2.20$
  13. Mouth width: $|r_{mx} - l_{mx}| \ge 0.35 \, \Delta x_e$
* **Heuristic Quality (`compute_face_quality`, lines 599–619):**
  $$Q_{\text{heur}} = \text{clip}_{[0,1]}\!\left(0.35 \cdot s_{\text{det}} + 0.25 \cdot \min\!\left(1, \frac{\min(w, h)}{96}\right) + 0.25 \cdot \min\!\left(1, \frac{\text{LapVar}}{120}\right) + 0.15 \cdot f_{\text{pose}}\right)$$
  where $f_{\text{pose}} = 1.0$ if `is_frontal_face` else $0.3$. Pass gate (`embedder.py:405-407`): $w \ge 24$, $h \ge 24$, $\text{LapVar} \ge 20.0$, $Q_{\text{heur}} \ge 0.35$.

#### D. Two-Stage Kalman + Hungarian ByteTrack ([tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L54-L313))
* **Note on Implementation:** Although [README.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/README.md#L8), [__init__.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/__init__.py#L8), and [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L12) reference `supervision`, `supervision` is **never imported anywhere** in the codebase. `tracker.py` implements a custom pure-NumPy/SciPy ByteTrack tracker.
* **8-D Constant-Velocity Kalman Filter (`_KalmanBoxTrack`, lines 54–97):** State vector $\mathbf{x} = [c_x, c_y, a, h, v_x, v_y, v_a, v_h]^T$ where $a = w/h$, clamping $a \ge 0.2$ and $h \ge 4.0$:
  $$\mathbf{P}_0 = \text{diag}(10, 10, 10, 10, 100, 100, 100, 100), \quad \mathbf{Q} = \text{diag}(1, 1, 0.01, 1, 0.25, 0.25, 0.005, 0.25), \quad \mathbf{R} = \text{diag}(1, 1, 0.05, 1)$$
  Standard linear Kalman predict/update with unit-timestep $\mathbf{F}$ ($\mathbf{F}_{i,i+4}=1$) and $\mathbf{H} = [\mathbf{I}_4 \mid \mathbf{0}_4]$.
* **Two-Stage Hungarian Association (`_associate_iou`, lines 284–313):** Minimizes cost $C_{ij} = 1 - \text{IoU}(b_i, b_j)$ via `scipy.optimize.linear_sum_assignment`, accepting pairs with $C_{ij} \le 1 - \text{min\_iou}$.
  * Stage 1: Detections $s \ge 0.40$ matched to active + lost tracks ($\text{min\_iou} = \max(0.20, \min(0.50, 1 - 0.75)) = 0.25$).
  * Stage 2: Detections $0.15 \le s < 0.40$ matched to remaining active tracks ($\text{min\_iou} = 0.25$).
  * Tracks unmatched for $> 30$ frames (`BYTETRACK_LOST_BUFFER`) are pruned.

#### E. Anti-Spoofing (`MiniFASNetV2`) ([liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/liveness.py#L39-L204))
* **Context Crop (`crop_for_liveness`, lines 39–72):** Effective scale $s_{\text{eff}} = \max(1.0, \min((H-1)/b_h, (W-1)/b_w, 2.7))$, centered on bbox and resized to `80x80` BGR float32 `[0..255]`.
* **Softmax & Decision (`check`, lines 171–197):** $\mathbf{p} = \text{softmax}(\mathbf{z})$, assigning `[print/bg, live, replay] = [p_0, p_1, p_2]` for 3-class outputs (or `[p_0, p_1, 0]` for 2-class). `status = "LIVE"` iff $p_{\text{live}} \ge 0.50$.

#### F. Embedding Extraction & Multi-Signal FIQA ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L469-L476), [quality.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/quality.py#L113-L148))
* **L2 Normalization & Pre-Norm Magnitude:** Raw 512-d output $\mathbf{e}_{\text{raw}}$ yields `embedding_norm` $= \|\mathbf{e}_{\text{raw}}\|_2$ and unit vector $\hat{\mathbf{e}} = \mathbf{e}_{\text{raw}} / \|\mathbf{e}_{\text{raw}}\|_2$.
* **Norm Quality Signal (`quality.py:126-129`):**
  $$q_{\text{norm}} = \begin{cases} \text{clip}_{[0,1]}\!\left(\dfrac{\|\mathbf{e}_{\text{raw}}\|_2 - 8.0}{18.0}\right) & \text{if } \|\mathbf{e}_{\text{raw}}\|_2 > 1.5 \\ Q_{\text{heur}} & \text{otherwise (e.g., pre-normalized AdaFace ONNX)} \end{cases}$$
* **Composite FIQA (`quality.py:131-139`):** Let $p_{\text{pose}} = 1.0$ if `pose_ok` else $0.2$:
  $$Q_{\text{comb}} = \begin{cases} 0.55 \, q_{\text{fiqa}} + 0.25 \, Q_{\text{heur}} + 0.10 \, q_{\text{norm}} + 0.10 \, p_{\text{pose}} & \text{if } q_{\text{fiqa}} \text{ available} \\ 0.70 \, Q_{\text{heur}} + 0.20 \, q_{\text{norm}} + 0.10 \, p_{\text{pose}} & \text{otherwise} \end{cases}$$

#### G. Vector-RAG Prototype Computation, FAISS Retrieval & Temporal Consensus ([rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L196-L240), [rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L458-L480), [recognizer.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/recognizer.py#L119-L251))
* **Similarity Metric:** Exact inner product on L2-normalized vectors via `faiss.IndexFlatIP(512)` (equivalent to cosine similarity $\text{sim}(\hat{\mathbf{q}}, \hat{\mathbf{p}}) = \hat{\mathbf{q}}^T \hat{\mathbf{p}} \in [-1, 1]$).
* **Prototype Construction (`compute_prototype`, `rag_store.py:197-210`):** Given $N_i$ stored unit vectors $\hat{\mathbf{e}}_{i,j}$ (capped at latest `25` per identity, `rag_store.py:342`) and weights $w_{i,j} = \max(0.05, q_{i,j})$:
  * `quality_weighted_centroid` (default): $\mathbf{p}_i = \sum_{j=1}^{N_i} w_{i,j} \hat{\mathbf{e}}_{i,j}, \quad \hat{\mathbf{p}}_i = \mathbf{p}_i / \|\mathbf{p}_i\|_2$
  * `mean_centroid`: same with uniform weights $w_{i,j} = 1$
  * `exemplar_max`: stores all $N_i$ individual vectors; identity score is $\max_{j} (\hat{\mathbf{q}}^T \hat{\mathbf{e}}_{i,j})$ (`rag_store.py:467-474`)
* **Single-Frame Vote + Margin Rule (`recognizer.py:120-131`):** Let sorted gallery scores be $s_1 \ge s_2 \ge \dots$. Vote is recorded as `best_pid` iff:
  $$s_1 \ge \tau_{\text{sim}} \; (0.40) \quad \text{AND} \quad \big(|\mathcal{G}_{\text{hits}}| = 1 \;\text{or}\; s_1 - s_2 \ge \tau_{\text{margin}} \; (0.02)\big)$$
* **Temporal Consensus (`_evaluate_consensus`, `recognizer.py:240-251`):** Maintains `deque(maxlen=8)`. An identity commits when any non-null `person_id` accumulates $\ge 3$ votes (`CONSENSUS_MIN_VOTES`), or immediately in `low_fps_mode`.
* **Candidate Buffer Prototype Fallback (`recognizer.py:144-165`):** Once the track accumulates `4` samples (`CANDIDATE_MIN_EMBEDDINGS`; `1` in `low_fps_mode`), computes the quality-weighted centroid and matches against FAISS if $s_1 \ge \tau_{\text{sim}}$ (note: `MARGIN_THRESHOLD` is **not** checked on this fallback path).
* **Pending Unknown Matching (`rag_store.py:533-545`):** Compares candidate prototype against pending `.npy` vectors via exact dot product $\max(\mathbf{E}_{\text{pend}} \hat{\mathbf{q}}) \ge 0.38$ (`PENDING_SIMILARITY_THRESHOLD`).

#### H. Loss Functions & Research Metrics
* **Training Loss Functions:** `[NOT FOUND IN REPO]`. No training loop, backpropagation, or loss definitions exist; all backbones and auxiliary networks are loaded as frozen pretrained ONNX inference graphs.
* **Research Evaluation Metrics (`research/`):**
  * [exp_backbones.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_backbones.py#L25-L47): Rank-1 accuracy, ROC-AUC, $\text{EER} = \frac{1}{2}(\text{FPR}_{i^*} + \text{FNR}_{i^*})$ at $i^* = \arg\min_i |\text{FNR}_i - \text{FPR}_i|$, $\text{TAR}@\text{FAR} \in \{10^{-2}, 10^{-3}\}$.
  * [exp_fiqa_edc.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_fiqa_edc.py#L28-L40), [exp_fiqa_edc.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_fiqa_edc.py#L108): Error-vs-Discard Characteristic (EDC) FNMR across 11 discard fractions $f \in [0, 0.50]$, integrated via trapezoidal rule (`np.trapezoid`) for partial AUC (`pAUC`).
  * [exp_liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_liveness.py#L87-L102): ISO/IEC 30107-3 PAD metrics: $\text{BPCER}$, $\text{APCER}_{\text{species}}$, $\text{APCER} = \max(\text{APCER}_{\text{print}}, \text{APCER}_{\text{replay}})$, $\text{ACER} = \frac{1}{2}(\text{APCER} + \text{BPCER})$, ROC-AUC.
  * [exp_geometry_latency.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_geometry_latency.py#L75-L97): Cosine `silhouette_score`, mean pairwise intra-class cosine similarity, mean nearest-impostor margin $\hat{\mathbf{v}}^T \hat{\mathbf{c}}_y - \max_{k \neq y} \hat{\mathbf{v}}^T \hat{\mathbf{c}}_k$.

---

## 4. System Parameters & Tech Stack Table

### 4.1 Tech Stack & Dependencies

| Component | Specification in Repo | Source Citation |
|---|---|---|
| **Python Version** | `python:3.11-slim` (Docker); local constraint `[NOT SPECIFIED IN requirements.txt]` | [Dockerfile](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/Dockerfile#L1) |
| **Web & API Framework** | `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `python-multipart>=0.0.9`, `websockets>=13.0`, `pydantic>=2.7.0`, `httpx>=0.27.0` | [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L1-L14) |
| **Computer Vision & Numerics** | `opencv-python-headless>=4.9.0`, `numpy>=1.26.0`, `scipy>=1.11.0`, `Pillow>=10.0.0` | [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L6-L13) |
| **Inference & Vector Index** | `onnx>=1.16.0`, `onnxruntime>=1.18.0`, `faiss-cpu>=1.8.0` | [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L9-L11) |
| **Declared Unused Package** | `supervision>=0.22.0` (listed in `requirements.txt`, never imported) | [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L12), [tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L1-L32) |
| **Research Dependencies** | `matplotlib>=3.8.0`, `scikit-learn>=1.4.0` | [requirements-research.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements-research.txt#L1-L2) |
| **System Libs (Docker)** | `libglib2.0-0`, `libgomp1` (OpenCV headless + ORT OpenMP) | [Dockerfile](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/Dockerfile#L15-L18) |
| **ORT Hardware Priority** | `CUDAExecutionProvider` -> `OpenVINOExecutionProvider` -> `CPUExecutionProvider`; `ORT_ENABLE_ALL`, `ORT_SEQUENTIAL`, `intra_op = physical cores`, `inter_op = 1` | [ort_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/ort_utils.py#L57-L107) |
| **GPU / CUDA Hardware Requirement** | Optional (`CPUExecutionProvider` default; `requirements.txt` installs CPU `onnxruntime` and `faiss-cpu`) | [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L10-L11), [ort_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/ort_utils.py#L66-L72) |

### 4.2 System Parameters & Hyperparameters

| Parameter | Symbol / Env Var | Default Value | Description / Citation |
|---|---|---|---|
| **Detector Pack** | `FACE_MODEL_PACK` | `"buffalo_l"` | `"buffalo_l"` (`det_10g.onnx`) or `"buffalo_s"` (`det_500m.onnx`) ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L21)) |
| **Detector Input Resolution** | `FACE_DET_SIZE` | `640` (`640x640`) | `640` or `320` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L25-L26)) |
| **Detector Confidence** | `FACE_DET_THRESHOLD` | `0.48` | SCRFD score gate ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L27)) |
| **Detector NMS IoU** | `FACE_DET_NMS` | `0.40` | Greedy NMS threshold ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L28)) |
| **Minimum Face Box Size** | `FACE_MIN_SIZE_PX` | `24` px | Min bbox `w` and `h` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L29)) |
| **Recognition Backbone** | `FACE_RECOGNITION_BACKBONE` | `"arcface_r50"` | `"arcface_r50"` \| `"arcface_mobile"` \| `"adaface_ir50"` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L36)) |
| **Aligned Crop Resolution** | Hardcoded `ARCFACE_DST_112` | `112 x 112` | 5-pt Umeyama aligned face resolution ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L46-L103)) |
| **Embedding Dimension** | `EMBEDDING_DIM` | `512` | L2-normalized vector dimension ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L61)) |
| **Batch Size (All ONNX Models)** | Fixed per-face inference | `1` (`(1, 3, H, W)`) | All ONNX sessions run single-sample batch=1 ([embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L462), [liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/liveness.py#L169), [quality.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/quality.py#L107)) |
| **Anti-Spoof Liveness Toggle & Threshold** | `FACE_ENABLE_LIVENESS`, `FACE_LIVENESS_THRESHOLD` | `True`, `0.50` | MiniFASNetV2 `80x80`, `2.7x` context scale ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L39-L40), [liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/liveness.py#L42-L44)) |
| **Neural FIQA Toggle** | `FACE_ENABLE_NEURAL_FIQA` | `True` | `ediffiqa_t.onnx`, `112x112` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L41)) |
| **Sharpness & Heuristic Quality Gates** | `FACE_SHARPNESS_THRESHOLD`, `FACE_MIN_QUALITY` | `20.0`, `0.35` | Laplacian variance & composite heuristic thresholds ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L44-L45)) |
| **Cosine Similarity & Margin Thresholds** | `FACE_SIMILARITY_THRESHOLD`, `FACE_MARGIN_THRESHOLD` | `0.40`, `0.02` | FAISS IndexFlatIP match & top1-top2 margin ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L62-L63)) |
| **RAG Retrieval Mode** | `FACE_RAG_MODE` | `"quality_weighted_centroid"` | `"exemplar_max"` \| `"mean_centroid"` \| `"quality_weighted_centroid"` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L67)) |
| **Pending Queue Threshold & Cap** | `PENDING_SIMILARITY_THRESHOLD`, `PENDING_QUEUE_MAX` | `0.38`, `40` | Max 12 vectors/pending ID; max 25 embeddings/enrolled ID ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L64-L65), [rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L342), [rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/rag_store.py#L555)) |
| **ByteTrack Thresholds** | `BYTETRACK_ACTIVATION_THRESHOLD`, `LOST_BUFFER`, `MATCHING_THRESHOLD` | `0.40`, `30`, `0.75` (`_low_thresh=0.15`) | High/low det split, 30-frame buffer, clamped `min_iou=0.25` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L70-L72), [tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L112-L117)) |
| **Recognition Stride & Consensus** | `RECOGNITION_EVERY_N_FRAMES`, `CANDIDATE_MIN_EMBEDDINGS`, `TEMPORAL_WINDOW_SIZE`, `CONSENSUS_MIN_VOTES` | `3`, `4`, `8`, `3` | Track buffer cap = `10` ([config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L73-L76), [tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L226)) |
| **Model Weights on Disk** | `./models/...` | `[NOT FOUND IN REPO]` | `models/` is `.gitignore`d; download URLs defined in [download_models.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/scripts/download_models.py#L37-L76). Exact file MB/SHA-256 not stored in repo |
| **Legacy Unused Path Constants** | `CROPS_DIR`, `PENDING_CROPS_DIR` | `data/crops`, `data/pending_crops` | Defined in [config.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/config.py#L16-L17) but superseded by `data/backbones/<backbone>/` |

---

## 5. Datasets & Evaluation Protocol

### 5.1 Referenced Datasets (On-Disk Status: `[NOT FOUND IN REPO]`)
All dataset and cache directories (`research/dataset/`, `research/_cache/`, `data/`) are `.gitignore`d and **no raw datasets, test videos, or pre-downloaded images exist inside the repository**. The codebase references:

1. **LFW Subset (`sklearn.datasets.fetch_lfw_people`):**
   * Configured in [dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L48-L112): `min_faces_per_person=12`, `resize=1.0`, `color=True`, `funneled=True`. Sorts identities by image count descending and exports top `max_identities` (`8` in `--quick` mode, `15` in full mode) with `max_per_person` (`8` in `--quick`, `15` in full mode) ([run_experiments.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/run_experiments.py#L54-L60)).
   * **Synthetic Padding Preprocessing:** Each LFW image is bicubic-upscaled to `188x250` and padded with an `80 px` gray border `(120, 120, 120)` (`348x410` JPEG `q=95`) so SCRFD reliably detects 5-point landmarks ([dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L103-L108)).
   * **Ingestion Filter:** `load_labeled_samples()` detects with `det_threshold=0.25`, picks the largest bbox, aligns to `112x112`, and retains identities with `>= 2` valid faces ([dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L142-L163)).
2. **Controlled Synthetic Degradation Suite (`DEGRADATIONS`):**
   * Defined in [dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L25-L32) and [dataset_utils.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/dataset_utils.py#L168-L190), applied directly to aligned `112x112` crops:
     * `clean`: identity copy
     * `low_res_32`: `cv2.INTER_AREA` downsample to `32x32` -> `cv2.INTER_CUBIC` upsample to `112x112`
     * `blur_sigma2`: `cv2.GaussianBlur(..., (9, 9), sigmaX=2.0)`
     * `blur_sigma4`: `cv2.GaussianBlur(..., (15, 15), sigmaX=4.0)`
     * `low_light`: gamma darken $(I/255)^{2.5} \times 255$ + additive Gaussian noise $\mathcal{N}(0, 8.0^2)$
     * `occlusion`: solid BGR `(45, 55, 72)` rectangle from `(10, 68)` to `(102, 112)` (mouth/chin mask)
3. **Presentation Attack Detection (PAD) Dataset (`research/spoof_dataset/`):**
   * User-supplied directory expecting `live/*.jpg`, `print/*.jpg`, and `replay/*.jpg` ([README.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/README.md#L70-L73), [exp_liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_liveness.py#L36-L63)). No auto-downloader exists; Experiment 4 skips cleanly if empty.
4. **Developer Hardcoded Optional Test Image:**
   * [test_liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_liveness.py#L82) and [test_quality_fiqa.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_quality_fiqa.py#L23) optionally check an absolute local path (`/home/bo/.../actor.png`), which does not exist in the repository.
5. **Pretrained Weight Provenance (Inferred from Filenames/Docstrings Only):**
   * `w600k_r50.onnx` / `w600k_mbf.onnx` (WebFace600K) and `adaface_ir50_ms1mv2.onnx` (MS1MV2) ([download_models.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/scripts/download_models.py#L42-L75), [embedder.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/embedder.py#L71)).

### 5.2 Experimental & Unit Test Protocols Implemented

| Suite / Experiment | Split & Protocol | Fixed Parameters & Conditions | Code Reference |
|---|---|---|---|
| **Exp 1: Backbone & Degradation Benchmark** | Gallery = clean sample `[0]` per identity; Probes = samples `[1..N]` across all 6 `DEGRADATIONS` | Closed-set Rank-1 + pairwise genuine vs impostor ROC-AUC, EER, TAR@FAR=`1e-2`, `1e-3` across all cached backbones | [exp_backbones.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_backbones.py#L50-L128) |
| **Exp 2: FIQA EDC Ablation** | Gallery = clean `[0]`; Probes = `[1..N]` assigned cyclically across `("clean", "low_res_32", "blur_sigma2", "blur_sigma4", "low_light")` | Backbone fixed to `arcface_r50`; `similarity_threshold=0.40`; 11 discard steps `[0%, 50%]`; compares `random`, `laplacian_blur`, `embedding_l2_norm`, `ediffiqa_t` | [exp_fiqa_edc.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_fiqa_edc.py#L43-L115) |
| **Exp 3: RAG & Consensus Ablation** | **Part A:** Filters `len >= 6` (fallback all); injects `blur_sigma4` at `idx==1`; compares `1/3/5-shot` vs `exemplar_max`, `mean_centroid`, `quality_weighted_centroid`. **Part B:** `persons[:-2]` enrolled (2-shot) vs `persons[-2:]` unknown; repeats `embs[2:]` up to 8 frames (genuine) and 6 frames (impostor) | Uses stub `_SimTracker` (no real video/ByteTrack); tests `CONSENSUS_MIN_VOTES` $\in \{1, 3, 5\}$ at `similarity_threshold=0.35` | [exp_rag_consensus.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_rag_consensus.py#L28-L185) |
| **Exp 4: PAD Liveness Benchmark** | Evaluates `spoof_dataset/live` vs `print` and `replay` | Uses SCRFD `det_threshold=0.35` (fallback center 70%x80% box); `LIVENESS_THRESHOLD=0.50`; computes BPCER, per-species APCER, ACER, ROC-AUC | [exp_liveness.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_liveness.py#L28-L129) |
| **Exp 5: Geometry & Latency Profiler** | **Part A:** All samples embedded via `arcface_r50` for t-SNE/PCA + Cosine Silhouette + intra-class cosine + nearest-impostor margin. **Part B:** Single sample `dataset[persons[0]][0]` timed after 2 warmup runs over `n_iters` (`10` quick, `25` full, default `20`) | Profiles 7 stages individually; calculates `uncommitted_frame_ms` (sum of all 7) and `steady_tracked_frame_ms` (`SCRFD + ByteTrack`) | [exp_geometry_latency.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/exp_geometry_latency.py#L46-L237) |
| **Unit & Integration Tests (`tests/`)** | 7 test modules (`test_api.py`, `test_liveness.py`, `test_multi_sample_rag.py`, `test_quality_fiqa.py`, `test_quality_gates.py`, `test_rag_store.py`, `test_recognizer.py`) | Synthetic arrays, `_MockEmbedder`, `_StubEmbedder`, `_AlwaysSpoofLiveness`, `TestClient` (including WebSocket 7-frame commit test); ONNX tests `skipTest` when models are absent | [tests/test_api.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_api.py#L17-L157), [tests/test_recognizer.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_recognizer.py#L44-L92) |

---

## 6. Existing Quantitative Results & Logs

No pre-executed experimental outputs, benchmark tables, CSV files, notebooks, or log files exist in the repository (`research/results/` is `.gitignore`d and absent). **Nothing was fabricated or extrapolated.**

| Metric / Result Category | Stored Value in Repository | Expected Output Location (Unpopulated) |
|---|---|---|
| **Rank-1 Accuracy / ROC-AUC / EER / TAR@FAR (Exp 1)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp1_backbones` |
| **FIQA EDC pAUC (0–50%) & FNMR @ 0/30/50% (Exp 2)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp2_fiqa_edc` |
| **Multi-Shot RAG Rank-1, Cosine Margin, Time-to-Lock, FAR, ID Flips (Exp 3)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp3_rag_consensus` |
| **PAD Metrics: APCER, BPCER, ACER, ROC-AUC (Exp 4)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp4_liveness` |
| **Embedding Geometry: Silhouette Score, Intra-Class Cosine, Impostor Margin (Exp 5)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp5_geometry_latency.geometry` |
| **Per-Stage Latency (Mean, P50, P95 ms) & FPS (Exp 5)** | `[NOT FOUND IN REPO]` | `research/results/metrics.json` -> `exp5_geometry_latency.latency` |
| **Precision / Recall / F1 / Confusion Matrix / FRR Curves** | `[NOT FOUND IN REPO]` (not computed by any script) | N/A |
| **Generated Plots (`exp1_*.png` .. `exp5_*.png`) & `RESEARCH_REPORT.md`** | `[NOT FOUND IN REPO]` | `research/results/` ([report.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/research/report.py#L13-L137)) |

*(Note: Hardcoded values in `tests/`—e.g., `similarity > 0.99` in [test_rag_store.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_rag_store.py#L35) or `embedding_norm > 5.0` in [test_quality_fiqa.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_quality_fiqa.py#L30)—are unit-test assertions on synthetic/external inputs, not empirical benchmarks.)*

---

## 7. Gap Audit (Crucial for IEEE Paper)

To write a rigorous IEEE-style conference paper and university project report comparing your proposed pipeline against established baselines, the following concrete gaps exist in the current repository:

### 7.1 Missing Artifacts & `.gitignore`d Dependencies (Zero Reproducible Numbers Stored)
1. **No Cached Weights, Datasets, or Results in Repo:** `models/`, `research/dataset/`, `research/spoof_dataset/`, and `research/results/` are absent. Until `scripts/download_models.py --models all` and `research.run_experiments` are run (and `research/spoof_dataset/` is populated), there are **zero empirical tables or figures**.
2. **No Spoof Dataset Included or Auto-Fetched:** `exp_liveness.py` requires manual placement of `live/*.jpg`, `print/*.jpg`, and `replay/*.jpg`. Without a standard public PAD dataset (e.g., CelebA-Spoof, OULU-NPU, Replay-Attack, or a documented team-captured protocol), Section IV/PAD experiments will automatically skip.

### 7.2 Missing Baseline Comparisons (Critical for IEEE Comparative Evaluation)
While the repo already includes *internal* ablations across 3 recognition backbones (`exp1`), 4 FIQA signals (`exp2`), 3 RAG prototype modes + 3 vote thresholds (`exp3`), it lacks external/system-level baselines:
1. **No Face Detector Baseline Comparison:** Only `SCRFD` (`det_10g` / `det_500m`) is implemented. There is no script comparing SCRFD against classical or peer detectors (e.g., Haar Cascade, MTCNN, RetinaFace, YuNet, or YOLOv8-Face) on detection AP, landmark error, or CPU latency.
2. **No Multi-Object Tracker / End-to-End Video Baseline:** There is **zero video evaluation script** in `research/`. You cannot currently report `MOTA`, `IDF1`, `HOTA`, `IDSW` (ID switches), or FPS speedups on real multi-person videos comparing:
   * Baseline A: Naive frame-by-frame detection + recognition (no ByteTrack, no stride, no commit cache)
   * Baseline B: Basic IoU / SORT tracker without two-stage low-confidence ByteTrack association
   * Proposed: Full two-stage ByteTrack + stride-3 + commit-cached decoupled pipeline
3. **No Anti-Spoofing Baseline Comparison:** `exp_liveness.py` evaluates only `MiniFASNetV2.onnx` at a fixed `0.50` threshold. There is no baseline comparison (e.g., MiniFASNetV1SE, multi-scale `2.7x + 4.0x` fusion, LBP/color-texture + SVM, or threshold-sweep DET curve / HTER) nor any measurement of **spoof penetration rate through the full end-to-end pipeline**.
4. **No Gallery Scaling / Indexing Baseline:** `FaceRAGStore` uses flat brute-force `FAISS IndexFlatIP`. There is no benchmark comparing `IndexFlatIP` vs `IndexIVFFlat` / `IndexHNSWFlat` or brute-force NumPy dot product as gallery size scales ($N = 10^2, 10^3, 10^4, 10^5$ identities).

### 7.3 Evaluation Protocol & Statistical Rigor Deficiencies
1. **LFW Sample Size Too Small for `TAR@FAR=1e-3`:** `run_experiments.py` limits LFW to `8x8` (`--quick`) or `15x15` (full). With `8` identities and `7` probes/person (`56` genuine, `392` impostor pairs), a single false accept corresponds to $\text{FAR} \approx 2.55 \times 10^{-3} > 10^{-3}$, making `TAR@FAR=1e-3` statistically coarse/degenerate. Official protocols (e.g., LFW 6,000-pair 10-fold verification, CFP-FP, AgeDB-30, CPLFW, or IJB-B/C) are not implemented.
2. **Artificial LFW Upscaling & Gray Border Padding:** `dataset_utils.py:104-107` upscales LFW images to `188x250` and pads `80 px` gray borders `(120,120,120)`, altering native aspect ratios, spatial frequencies, and blur/size distributions.
3. **Missing Multi-Seed / Cross-Validation Variance:** `exp1`–`exp3` fix sample `[0]` as the single clean enrollment gallery without k-fold gallery rotation, standard deviations, or confidence intervals.
4. **Composite FIQA Formula Not Evaluated in `exp2`:** `exp_fiqa_edc.py` benchmarks `ediffiqa_t`, `embedding_l2_norm`, and `laplacian_blur` individually, but **omits the actual production weighted fusion formula (`QualityTelemetry.combined_quality`)** defined in `quality.py:132-137`.
5. **Simulated Video Consensus Without Real Video Dynamics in `exp3`:** `exp_rag_consensus.py` substitutes `_SimTracker` over repeated static LFW embeddings (`seq = embs[2:] + embs[2:]`) instead of real video clips with motion blur, pose shifts, and ByteTrack state transitions.
6. **Missing Precision, Recall, F1, FRR & Operating-Point Consistency:** None of the scripts compute Precision, Recall, F1-score, or confusion matrices. Furthermore, threshold conventions drift across modules: `config.py` sets `SIMILARITY_THRESHOLD = 0.40` (used in `exp2`), while `exp3` Part B hardcodes `0.35`, and `exp3` Part A records margins without enforcing `MARGIN_THRESHOLD = 0.02`.
7. **Extrapolated Rather Than Measured End-to-End FPS & Missing Resource Footprint:** `exp5` computes `steady_tracked_fps` analytically by summing single-image `SCRFD + ByteTrack` mean latencies (`exp_geometry_latency.py:189`) rather than timing real multi-face video streams (`N=1, 3, 5, 10` faces, varying `DET_SIZE=320` vs `640`, `buffalo_s` vs `buffalo_l`). Memory footprint (RSS/VRAM), FLOPs, parameter counts, and ONNX file sizes are not logged.

### 7.4 Codebase & Documentation Discrepancies to Fix Before Reporting
1. **`supervision` Attribution Mismatch:** [README.md](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/README.md#L8) and [__init__.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/__init__.py#L8) credit `supervision` for ByteTrack, and [requirements.txt](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/requirements.txt#L12) installs `supervision>=0.22.0`, whereas [tracker.py](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/tracker.py#L1-L313) uses a custom NumPy/SciPy implementation. Update paper methodology (and README) to accurately describe the custom NumPy/SciPy ByteTrack implementation.
2. **Margin Check Asymmetry in `recognizer.py`:** `MARGIN_THRESHOLD = 0.02` is enforced in single-frame voting ([recognizer.py:126](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/recognizer.py#L126)), but omitted in the candidate prototype fallback ([recognizer.py:155](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/recognizer.py#L155)).
3. **Pipeline Ordering Difference (`process_frame` vs `analyze_image`):** `process_frame` checks liveness *before* extracting embeddings ([pipeline.py:216-238](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L216-L238)), whereas `analyze_image` extracts embeddings *before* checking liveness ([pipeline.py:371-398](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L371-L398)).
4. **Hardcoded Developer Local Paths in Tests:** [test_liveness.py:82](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_liveness.py#L82) and [test_quality_fiqa.py:23](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/tests/test_quality_fiqa.py#L23) contain developer-specific `/home/bo/.../actor.png` paths (harmless at runtime due to `os.path.exists` guards, but messy for artifact reproducibility).

---

## 8. Core Code Excerpts (Appendix A Candidate)

The single most representative core algorithm block in the codebase is the **Decoupled Track-Gated Anti-Spoofing, Embedding, FIQA, and Temporal-Consensus Vector-RAG Loop** inside `FaceRecognitionPipeline.process_frame` ([pipeline.py#L196-L270](file:///C:/Users/hp/.gemini/antigravity/scratch/face_recognition_rm_research/face_recognition_rm_sandbox/face_engine/pipeline.py#L196-L270), 75 lines verbatim):

```python
        # 3. Decoupled Liveness -> Embedding -> FIQA -> FAISS RAG (ONLY uncommitted tracks)
        do_rec = True if low_fps_mode else (frame_idx % RECOGNITION_EVERY_N_FRAMES == 0)
        results_map: Dict[int, RecognitionResult] = {}
        new_event: Optional[Dict[str, Any]] = None

        for tf in tracked_faces:
            cached = ctx.recognizer.get_cached_result(tf.track_id)
            if ctx.recognizer.is_track_committed(tf.track_id) and cached is not None:
                results_map[tf.track_id] = cached
                continue

            if not tf.is_quality:
                results_map[tf.track_id] = RecognitionResult(
                    status="low_quality",
                    label=f"Low Quality ({tf.quality_score:.2f})",
                )
                continue

            if do_rec:
                # 3a. Anti-spoof liveness gate before biometric matching
                live_res = self.liveness.check(
                    frame, tf.bbox, threshold=live_thresh, enabled=enable_liveness
                )
                ctx.track_liveness[tf.track_id] = live_res
                if not live_res.is_live:
                    rec = ctx.recognizer.classify(
                        track_id=tf.track_id,
                        embedding=None,
                        tracker=ctx.tracker,
                        is_live=False,
                    )
                    results_map[tf.track_id] = rec
                    continue

                # 3b. Extract 512-d embedding from active backbone
                matched_fr = _find_matching_fr(tf.bbox, fr_by_box)
                emb = tf.embedding
                emb_norm = tf.embedding_norm
                if emb is None and matched_fr is not None:
                    emb = self.embedder.extract_embedding(frame, matched_fr)
                    emb_norm = getattr(matched_fr, "embedding_norm", 0.0)
                    tf.embedding = emb
                    tf.embedding_norm = emb_norm

                # 3c. Structured FIQA + pose + norm telemetry
                q_tel = self.quality_assessor.assess(
                    pose_ok=tf.is_frontal,
                    laplacian_var=tf.sharpness,
                    heuristic_quality=tf.quality_score,
                    aligned_crop=tf.aligned_crop,
                    embedding_norm=emb_norm,
                )
                ctx.track_quality[tf.track_id] = q_tel

                if emb is not None:
                    ctx.tracker.add_candidate_sample(
                        tf.track_id,
                        emb,
                        tf.crop,
                        quality_weight=q_tel.combined_quality,
                    )

                # 3d. Temporal consensus + FAISS RAG match
                rec = ctx.recognizer.classify(
                    track_id=tf.track_id,
                    embedding=emb,
                    tracker=ctx.tracker,
                    auto_enroll=auto_enroll,
                    low_fps_mode=low_fps_mode,
                    is_frontal=tf.is_frontal,
                    similarity_threshold=sim_thresh,
                    is_live=True,
                )
                results_map[tf.track_id] = rec
```
