"""
Face Recognition Engine
=======================
Standalone deep learning face detection, tracking, and Vector RAG recognition package.

Pipeline:
    1. Detection  : SCRFD (InsightFace buffalo_l ONNX) + 5-point anatomical quality gates
    2. Tracking   : ByteTrack (via supervision) for stable cross-frame track IDs
    3. Embedding  : ArcFace 512-d L2-normalised biometric vectors (decoupled per track)
    4. Vector RAG : FAISS IndexFlatIP cosine retrieval + local persistent identity store
"""

from face_engine.config import DEFAULT_CONFIG

__all__ = [
    "DEFAULT_CONFIG",
    "FaceEmbedder",
    "FaceResult",
    "FaceLivenessDetector",
    "LivenessResult",
    "FaceQualityAssessor",
    "QualityTelemetry",
    "FaceTracker",
    "TrackedFace",
    "FaceRAGStore",
    "FaceRecognizer",
    "RecognitionResult",
    "FaceRecognitionPipeline",
]


def __getattr__(name: str):
    if name in ("FaceEmbedder", "FaceResult"):
        from face_engine.embedder import FaceEmbedder, FaceResult
        return {"FaceEmbedder": FaceEmbedder, "FaceResult": FaceResult}[name]
    if name in ("FaceLivenessDetector", "LivenessResult"):
        from face_engine.liveness import FaceLivenessDetector, LivenessResult
        return {"FaceLivenessDetector": FaceLivenessDetector, "LivenessResult": LivenessResult}[name]
    if name in ("FaceQualityAssessor", "QualityTelemetry"):
        from face_engine.quality import FaceQualityAssessor, QualityTelemetry
        return {"FaceQualityAssessor": FaceQualityAssessor, "QualityTelemetry": QualityTelemetry}[name]
    if name in ("FaceTracker", "TrackedFace"):
        from face_engine.tracker import FaceTracker, TrackedFace
        return {"FaceTracker": FaceTracker, "TrackedFace": TrackedFace}[name]
    if name == "FaceRAGStore":
        from face_engine.rag_store import FaceRAGStore
        return FaceRAGStore
    if name in ("FaceRecognizer", "RecognitionResult"):
        from face_engine.recognizer import FaceRecognizer, RecognitionResult
        return {"FaceRecognizer": FaceRecognizer, "RecognitionResult": RecognitionResult}[name]
    if name == "FaceRecognitionPipeline":
        from face_engine.pipeline import FaceRecognitionPipeline
        return FaceRecognitionPipeline
    raise AttributeError(f"module 'face_engine' has no attribute {name!r}")
