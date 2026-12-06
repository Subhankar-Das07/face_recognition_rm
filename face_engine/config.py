"""
config.py — Configuration constants for the standalone Face Recognition & RAG engine.
All paths, hardware settings, and model toggles can be overridden via environment variables.
"""

import os

# ── Storage Paths ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("FACE_DATA_DIR", os.path.join(BASE_DIR, "data"))
MODELS_CACHE_DIR = os.environ.get("FACE_MODELS_DIR", os.path.join(BASE_DIR, "models"))
RESEARCH_DIR = os.path.join(BASE_DIR, "research")
RESEARCH_RESULTS_DIR = os.path.join(RESEARCH_DIR, "results")

UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
CROPS_DIR = os.path.join(DATA_DIR, "crops")
PENDING_CROPS_DIR = os.path.join(DATA_DIR, "pending_crops")

# ── Detection Model & Hardware Tuning ─────────────────────────────────────────
# Supported detector packs: "buffalo_l" (det_10g.onnx) | "buffalo_s" (det_500m.onnx)
MODEL_PACK = os.environ.get("FACE_MODEL_PACK", "buffalo_l")
INSIGHTFACE_MODEL_PACK = MODEL_PACK  # Backwards-compatible alias

# Detection input size: 640 (image / GPU / high-acc) or 320 (fast CPU webcam)
DET_SIZE = int(os.environ.get("FACE_DET_SIZE", "640"))
DETECTION_SIZE = (DET_SIZE, DET_SIZE)
DETECTION_THRESHOLD = float(os.environ.get("FACE_DET_THRESHOLD", "0.48"))
DETECTION_NMS_THRESHOLD = float(os.environ.get("FACE_DET_NMS", "0.40"))
MIN_FACE_SIZE_PX = int(os.environ.get("FACE_MIN_SIZE_PX", "24"))

# Warm-up ONNX sessions on FastAPI startup
WARMUP_ON_START = os.environ.get("FACE_WARMUP_ON_START", "true").lower() in ("1", "true", "yes")

# ── Recognition Backbone (Phase 2 pluggable selector) ─────────────────────────
# "arcface_r50" | "arcface_mobile" | "adaface_ir50"
RECOGNITION_BACKBONE = os.environ.get("FACE_RECOGNITION_BACKBONE", "arcface_r50")

# ── Anti-Spoofing / Liveness & FIQA (Phase 2 toggles) ─────────────────────────
ENABLE_LIVENESS = os.environ.get("FACE_ENABLE_LIVENESS", "true").lower() in ("1", "true", "yes")
LIVENESS_THRESHOLD = float(os.environ.get("FACE_LIVENESS_THRESHOLD", "0.50"))
ENABLE_NEURAL_FIQA = os.environ.get("FACE_ENABLE_NEURAL_FIQA", "true").lower() in ("1", "true", "yes")

# ── Quality & 5-Point Anatomical Pose Gates ───────────────────────────────────
SHARPNESS_THRESHOLD = float(os.environ.get("FACE_SHARPNESS_THRESHOLD", "20.0"))
MIN_FACE_QUALITY_SCORE = float(os.environ.get("FACE_MIN_QUALITY", "0.35"))

# Natural face bounding-box aspect ratio (width / height)
MIN_ASPECT_RATIO = 0.55
MAX_ASPECT_RATIO = 1.40

# Anatomical landmark geometry thresholds
MIN_INTEROCULAR_RATIO = 0.18
MIN_VERTICAL_SPAN_RATIO = 0.20
MIN_NOSE_MOUTH_SPAN_RATIO = 0.10
MAX_YAW_ASYMMETRY_RATIO = 0.45    # nose offset relative to eye span
MIN_PITCH_RATIO = 0.30            # eye-to-nose / nose-to-mouth
MAX_PITCH_RATIO = 2.20
MAX_ROLL_RATIO = 0.40             # |re_y - le_y| / |re_x - le_x|

# ── Vector RAG / FAISS Cosine Similarity (IndexFlatIP) ────────────────────────
EMBEDDING_DIM = 512
SIMILARITY_THRESHOLD = float(os.environ.get("FACE_SIMILARITY_THRESHOLD", "0.40"))
MARGIN_THRESHOLD = float(os.environ.get("FACE_MARGIN_THRESHOLD", "0.02"))
PENDING_SIMILARITY_THRESHOLD = 0.38
PENDING_QUEUE_MAX = 40
# Retrieval mode: "exemplar_max" | "mean_centroid" | "quality_weighted_centroid"
RAG_RETRIEVAL_MODE = os.environ.get("FACE_RAG_MODE", "quality_weighted_centroid")

# ── Tracking & Temporal Consensus ─────────────────────────────────────────────
BYTETRACK_ACTIVATION_THRESHOLD = 0.40
BYTETRACK_LOST_BUFFER = 30
BYTETRACK_MATCHING_THRESHOLD = 0.75
RECOGNITION_EVERY_N_FRAMES = 3
CANDIDATE_MIN_EMBEDDINGS = 4
TEMPORAL_WINDOW_SIZE = 8
CONSENSUS_MIN_VOTES = 3

# ── Annotation Colours (BGR for OpenCV) ───────────────────────────────────────
COLOR_KNOWN = (72, 199, 116)        # Green
COLOR_SCANNING = (240, 173, 78)     # Blue/Cyan
COLOR_UNKNOWN = (0, 145, 255)       # Orange
COLOR_LOW_QUALITY = (130, 130, 130) # Gray
COLOR_SPOOF = (68, 68, 239)         # Red (BGR)

# ── Identity Naming ───────────────────────────────────────────────────────────
PERSON_ID_PREFIX = "P"
AUTO_LABEL_PREFIX = "Person"

DEFAULT_CONFIG = {
    "detection_threshold": DETECTION_THRESHOLD,
    "similarity_threshold": SIMILARITY_THRESHOLD,
    "liveness_threshold": LIVENESS_THRESHOLD,
    "enable_liveness": ENABLE_LIVENESS,
    "auto_enroll": False,
    "draw_landmarks": True,
    "draw_track_id": True,
    "draw_hud": True,
}
