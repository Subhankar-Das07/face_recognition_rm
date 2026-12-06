"""
embedder.py — Pure ONNX Runtime SCRFD Detector, 5-Pt Umeyama Aligner & Pluggable Backbones.

Supported Recognition Backbones (all consume unified 112x112 5-pt Umeyama aligned face):
    - arcface_r50    : buffalo_l/w600k_r50.onnx (RGB, mean=127.5, std=127.5)
    - arcface_mobile : buffalo_s/w600k_mbf.onnx (RGB, mean=127.5, std=127.5)
    - adaface_ir50   : adaface/adaface_ir50.onnx (BGR, mean=127.5, std=127.5)
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_engine.config import (
    DETECTION_NMS_THRESHOLD,
    DETECTION_SIZE,
    DETECTION_THRESHOLD,
    MAX_ASPECT_RATIO,
    MAX_PITCH_RATIO,
    MAX_ROLL_RATIO,
    MAX_YAW_ASYMMETRY_RATIO,
    MIN_ASPECT_RATIO,
    MIN_FACE_QUALITY_SCORE,
    MIN_FACE_SIZE_PX,
    MIN_INTEROCULAR_RATIO,
    MIN_NOSE_MOUTH_SPAN_RATIO,
    MIN_PITCH_RATIO,
    MIN_VERTICAL_SPAN_RATIO,
    MODEL_PACK,
    MODELS_CACHE_DIR,
    RECOGNITION_BACKBONE,
    SHARPNESS_THRESHOLD,
)
from face_engine.ort_utils import create_ort_session

log = logging.getLogger(__name__)

# Canonical ArcFace/AdaFace 112x112 5-point destination template (Umeyama target)
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

BACKBONE_SPECS: Dict[str, dict] = {
    "arcface_r50": {
        "rel_path": os.path.join("buffalo_l", "w600k_r50.onnx"),
        "color": "RGB",
        "label": "ArcFace ResNet-50 (buffalo_l)",
    },
    "arcface_mobile": {
        "rel_path": os.path.join("buffalo_s", "w600k_mbf.onnx"),
        "color": "RGB",
        "label": "ArcFace MobileFaceNet (buffalo_s)",
    },
    "adaface_ir50": {
        "rel_path": os.path.join("adaface", "adaface_ir50.onnx"),
        "color": "BGR",
        "label": "AdaFace IR-50 (MS1MV2)",
    },
}


@dataclass
class FaceResult:
    """Structured output for one detected face in a frame."""

    bbox: np.ndarray                           # [x1, y1, x2, y2] int32
    raw_bbox: np.ndarray                       # float32 [x1, y1, x2, y2]
    score: float                               # SCRFD confidence [0, 1]
    crop: np.ndarray                           # BGR crop of the face
    is_quality: bool                           # Passed size + sharpness + quality gates
    is_frontal: bool = False                   # Passed 5-pt anatomical pose checks
    quality_score: float = 0.0                 # Composite quality [0, 1]
    sharpness: float = 0.0                     # Laplacian variance
    kps: Optional[np.ndarray] = None           # 5-point landmarks shape (5, 2)
    aligned_crop: Optional[np.ndarray] = None  # 112x112 BGR aligned crop
    embedding: Optional[np.ndarray] = None     # 512-d L2-normalised float32 vector
    embedding_norm: float = 0.0                # Pre-L2-normalization magnitude


def align_face_112(frame: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """
    Umeyama 5-point similarity transform to canonical 112x112 template.
    Uses 4-DOF partial affine (scale, rotation, translation — zero shear).
    """
    src = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    m, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST_112, method=cv2.LMEDS)
    if m is None:
        return cv2.resize(frame, (112, 112), interpolation=cv2.INTER_LINEAR)
    return cv2.warpAffine(frame, m, (112, 112), borderValue=0.0)


class SCRFDDetector:
    """Pure ONNX Runtime SCRFD face detector + 5-point landmark predictor."""

    def __init__(self, model_path: str, det_size: Tuple[int, int] = DETECTION_SIZE) -> None:
        self.model_path = model_path
        self.det_size = det_size
        self.session, self.provider = create_ort_session(model_path)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._anchor_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

        num_outs = len(self.output_names)
        if num_outs == 6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = False
        elif num_outs == 9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif num_outs == 10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = False
        elif num_outs == 15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True
        else:
            raise RuntimeError(f"Unsupported SCRFD output tensor count: {num_outs}")

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        centers = self._anchor_cache.get(key)
        if centers is None:
            grid = np.mgrid[:height, :width][::-1]
            centers = np.stack(grid, axis=-1).astype(np.float32)
            centers = (centers * stride).reshape((-1, 2))
            if self._num_anchors > 1:
                centers = np.stack([centers] * self._num_anchors, axis=1).reshape((-1, 2))
            self._anchor_cache[key] = centers
        return centers

    def detect(
        self,
        img: np.ndarray,
        thresh: float = DETECTION_THRESHOLD,
        nms_thresh: float = DETECTION_NMS_THRESHOLD,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if img is None or img.size == 0:
            return np.zeros((0, 5), dtype=np.float32), None

        input_w, input_h = self.det_size
        im_ratio = float(img.shape[0]) / float(img.shape[1])
        model_ratio = float(input_h) / float(input_w)
        if im_ratio > model_ratio:
            new_h = input_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = input_w
            new_h = max(1, int(new_w * im_ratio))

        det_scale = float(new_h) / float(img.shape[0])
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((input_h, input_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            (input_w, input_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_list: List[np.ndarray] = []
        bboxes_list: List[np.ndarray] = []
        kpss_list: List[np.ndarray] = []

        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + self.fmc].reshape(-1, 4) * stride
            kps_preds = (
                net_outs[idx + self.fmc * 2].reshape(-1, 10) * stride
                if self.use_kps
                else None
            )

            fh = input_h // stride
            fw = input_w // stride
            anchors = self._get_anchor_centers(fh, fw, stride)

            pos_inds = np.where(scores >= thresh)[0]
            if pos_inds.size == 0:
                continue

            pos_anchors = anchors[pos_inds]
            pos_dists = bbox_preds[pos_inds]
            x1 = pos_anchors[:, 0] - pos_dists[:, 0]
            y1 = pos_anchors[:, 1] - pos_dists[:, 1]
            x2 = pos_anchors[:, 0] + pos_dists[:, 2]
            y2 = pos_anchors[:, 1] + pos_dists[:, 3]
            bboxes_list.append(np.stack([x1, y1, x2, y2], axis=-1))
            scores_list.append(scores[pos_inds])

            if kps_preds is not None:
                pos_kps = kps_preds[pos_inds].copy()
                decoded_kps = np.zeros_like(pos_kps)
                decoded_kps[:, 0::2] = pos_anchors[:, 0:1] + pos_kps[:, 0::2]
                decoded_kps[:, 1::2] = pos_anchors[:, 1:2] + pos_kps[:, 1::2]
                kpss_list.append(decoded_kps.reshape((-1, 5, 2)))

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), None

        scores_all = np.concatenate(scores_list, axis=0)
        bboxes_all = np.vstack(bboxes_list) / det_scale
        order = scores_all.argsort()[::-1]

        pre_det = np.hstack((bboxes_all, scores_all[:, None])).astype(np.float32)
        pre_det = pre_det[order, :]
        keep = _nms(pre_det, nms_thresh)
        det = pre_det[keep, :]

        kpss_out = None
        if kpss_list:
            kpss_all = np.concatenate(kpss_list, axis=0) / det_scale
            kpss_out = kpss_all[order][keep]

        return det, kpss_out


class FaceEmbedder:
    """
    Pure ONNX Runtime SCRFD detector + pluggable 512-d face recognition backbone.
    Supports runtime switching between arcface_r50, arcface_mobile, and adaface_ir50.
    """

    def __init__(
        self,
        model_pack: str = MODEL_PACK,
        det_size: Tuple[int, int] = DETECTION_SIZE,
        recognition_backbone: str = RECOGNITION_BACKBONE,
        models_dir: str = MODELS_CACHE_DIR,
    ) -> None:
        self.model_pack = model_pack
        self.det_size = det_size
        self.models_dir = models_dir
        self.recognition_backbone = (
            recognition_backbone if recognition_backbone in BACKBONE_SPECS else "arcface_r50"
        )
        self._lock = threading.RLock()
        self._detector: Optional[SCRFDDetector] = None
        self._rec_sessions: Dict[str, tuple] = {}
        self._loaded = False
        self._provider = "CPUExecutionProvider"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def active_provider(self) -> str:
        return self._provider

    def available_backbones(self) -> List[dict]:
        out = []
        for name, spec in BACKBONE_SPECS.items():
            path = os.path.join(self.models_dir, spec["rel_path"])
            out.append(
                {
                    "name": name,
                    "label": spec["label"],
                    "available": os.path.exists(path),
                    "active": name == self.recognition_backbone,
                }
            )
        return out

    def set_backbone(self, backbone_name: str) -> str:
        if backbone_name not in BACKBONE_SPECS:
            raise ValueError(f"Unsupported backbone '{backbone_name}'. Valid: {list(BACKBONE_SPECS)}")
        path = os.path.join(self.models_dir, BACKBONE_SPECS[backbone_name]["rel_path"])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Backbone '{backbone_name}' ONNX weights not found at {path}. "
                f"Run: python scripts/download_models.py --models all"
            )
        with self._lock:
            self.recognition_backbone = backbone_name
            if self._loaded:
                self._ensure_backbone_loaded(backbone_name)
        return self.recognition_backbone

    def _resolve_detector_path(self) -> str:
        pack_dir = os.path.join(self.models_dir, self.model_pack)
        if self.model_pack == "buffalo_s":
            candidates = ["det_500m.onnx", "det_2.5g.onnx", "det_10g.onnx"]
        else:
            candidates = ["det_10g.onnx", "det_2.5g.onnx", "det_500m.onnx"]
        for name in candidates:
            p = os.path.join(pack_dir, name)
            if os.path.exists(p):
                return p
        # Fallback across packs if only one detector is cached
        for fallback_pack in ("buffalo_l", "buffalo_s"):
            for name in ("det_10g.onnx", "det_500m.onnx"):
                p = os.path.join(self.models_dir, fallback_pack, name)
                if os.path.exists(p):
                    return p
        raise RuntimeError(
            f"SCRFD detector weights missing in {self.models_dir}. Run: python scripts/download_models.py"
        )

    def _ensure_backbone_loaded(self, backbone_name: str):
        if backbone_name in self._rec_sessions:
            return self._rec_sessions[backbone_name]
        spec = BACKBONE_SPECS[backbone_name]
        rec_path = os.path.join(self.models_dir, spec["rel_path"])
        if not os.path.exists(rec_path):
            raise RuntimeError(
                f"Backbone weights missing for '{backbone_name}' at {rec_path}. "
                f"Run: python scripts/download_models.py --models all"
            )
        sess, provider = create_ort_session(rec_path)
        in_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]
        entry = (sess, in_name, out_names, spec["color"], provider)
        self._rec_sessions[backbone_name] = entry
        self._provider = provider
        return entry

    def _load(self) -> None:
        with self._lock:
            if self._detector is None:
                det_path = self._resolve_detector_path()
                self._detector = SCRFDDetector(det_path, det_size=self.det_size)
            self._ensure_backbone_loaded(self.recognition_backbone)
            self._loaded = True

    def warmup(self) -> bool:
        """Load ONNX sessions and execute one dummy forward pass."""
        try:
            with self._lock:
                self._load()
                dummy_frame = np.zeros((256, 256, 3), dtype=np.uint8)
                self._detector.detect(dummy_frame, thresh=0.9)
                sess, in_name, out_names, _, _ = self._ensure_backbone_loaded(
                    self.recognition_backbone
                )
                dummy_face = np.zeros((1, 3, 112, 112), dtype=np.float32)
                sess.run(out_names, {in_name: dummy_face})
            log.info(
                "[FaceEmbedder] Warm-up complete (backbone=%s, provider=%s).",
                self.recognition_backbone,
                self._provider,
            )
            return True
        except Exception as exc:
            log.warning("[FaceEmbedder] Warm-up skipped: %s", exc)
            return False

    def detect_faces(
        self,
        frame: np.ndarray,
        det_threshold: Optional[float] = None,
    ) -> List[FaceResult]:
        """Run SCRFD detection and 5-pt anatomical quality checks."""
        self._load()
        if frame is None or frame.size == 0:
            return []

        thresh = DETECTION_THRESHOLD if det_threshold is None else float(det_threshold)
        bboxes, kpss = self._detector.detect(frame, thresh=thresh)
        if bboxes.shape[0] == 0:
            return []

        results: List[FaceResult] = []
        for i in range(bboxes.shape[0]):
            score = float(bboxes[i, 4])
            raw_bbox = bboxes[i, 0:4].astype(np.float32)
            bbox = raw_bbox.astype(int)
            kps = kpss[i] if kpss is not None else None
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1

            crop = _safe_crop(frame, x1, y1, x2, y2)
            sharpness = compute_sharpness(crop)
            frontal = is_frontal_face(kps, bbox)
            quality_score = compute_face_quality(crop, score, kps, bbox, sharpness=sharpness)

            size_ok = (w >= MIN_FACE_SIZE_PX and h >= MIN_FACE_SIZE_PX)
            sharp_ok = (sharpness >= SHARPNESS_THRESHOLD)
            quality_ok = bool(size_ok and sharp_ok and quality_score >= MIN_FACE_QUALITY_SCORE)
            aligned = align_face_112(frame, kps) if kps is not None else None

            results.append(
                FaceResult(
                    bbox=bbox,
                    raw_bbox=raw_bbox,
                    score=score,
                    crop=crop,
                    is_quality=quality_ok,
                    is_frontal=frontal,
                    quality_score=quality_score,
                    sharpness=sharpness,
                    kps=kps,
                    aligned_crop=aligned,
                    embedding=None,
                    embedding_norm=0.0,
                )
            )
        return results

    def extract_embedding(
        self,
        frame: np.ndarray,
        face_res: FaceResult,
        backbone: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Extract 512-d L2-normalised embedding + pre-norm L2 magnitude."""
        self._load()
        if frame is None or frame.size == 0 or face_res.kps is None:
            return None

        aligned = face_res.aligned_crop
        if aligned is None:
            aligned = align_face_112(frame, face_res.kps)
            face_res.aligned_crop = aligned

        return self.extract_embedding_from_aligned(aligned, face_res=face_res, backbone=backbone)

    def extract_embedding_from_aligned(
        self,
        aligned_112_bgr: np.ndarray,
        face_res: Optional[FaceResult] = None,
        backbone: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Run active (or specified) recognition backbone directly on a 112x112 BGR aligned crop."""
        self._load()
        target_bb = backbone or self.recognition_backbone
        sess, in_name, out_names, color_order, _ = self._ensure_backbone_loaded(target_bb)

        img = aligned_112_bgr
        if img.shape[0] != 112 or img.shape[1] != 112:
            img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_LINEAR)

        swap_rb = (color_order == "RGB")
        blob = cv2.dnn.blobFromImage(
            img,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=swap_rb,
        )
        raw_out = sess.run(out_names, {in_name: blob})[0]
        raw_vec = raw_out.reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(raw_vec))
        emb = (raw_vec / norm) if norm > 0.0 else raw_vec
        if face_res is not None:
            face_res.embedding_norm = round(norm, 3)
            face_res.embedding = emb
        return emb

    def get_faces(
        self,
        frame: np.ndarray,
        extract_embeddings: bool = True,
        det_threshold: Optional[float] = None,
        backbone: Optional[str] = None,
    ) -> List[FaceResult]:
        faces = self.detect_faces(frame, det_threshold=det_threshold)
        if extract_embeddings:
            for face_res in faces:
                if face_res.is_quality:
                    self.extract_embedding(frame, face_res, backbone=backbone)
        return faces


# ── Helpers & Quality Gates ───────────────────────────────────────────────────

def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


def is_frontal_face(kps: Optional[np.ndarray], bbox: Optional[np.ndarray] = None) -> bool:
    if kps is None:
        return False
    try:
        pts = [(float(row[0]), float(row[1])) for row in kps]
    except (TypeError, ValueError, IndexError):
        return False
    if len(pts) < 5:
        return False

    le, re, nose, lm, rm = pts[0], pts[1], pts[2], pts[3], pts[4]
    lex, ley = le
    rex, rey = re
    nx, ny = nose
    lmx, lmy = lm
    rmx, rmy = rm

    eye_dx = rex - lex
    if eye_dx < 6.0:
        return False

    if bbox is not None:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        ar = w / h
        if ar < MIN_ASPECT_RATIO or ar > MAX_ASPECT_RATIO:
            return False

        le_ny, re_ny = (ley - y1) / h, (rey - y1) / h
        n_nx, n_ny = (nx - x1) / w, (ny - y1) / h
        lm_ny, rm_ny = (lmy - y1) / h, (rmy - y1) / h

        if not (0.08 <= le_ny <= 0.65 and 0.08 <= re_ny <= 0.65):
            return False
        if not (0.18 <= n_nx <= 0.82 and 0.22 <= n_ny <= 0.80):
            return False
        if not (0.48 <= lm_ny <= 0.98 and 0.48 <= rm_ny <= 0.98):
            return False
        if (eye_dx / w) < MIN_INTEROCULAR_RATIO:
            return False

        eye_y_avg = (ley + rey) * 0.5
        mouth_y_avg = (lmy + rmy) * 0.5
        if (mouth_y_avg - eye_y_avg) / h < MIN_VERTICAL_SPAN_RATIO:
            return False
        if (mouth_y_avg - ny) / h < MIN_NOSE_MOUTH_SPAN_RATIO:
            return False
    else:
        eye_y_avg = (ley + rey) * 0.5
        mouth_y_avg = (lmy + rmy) * 0.5

    if eye_y_avg >= ny or ny >= mouth_y_avg:
        return False
    if abs(rey - ley) / eye_dx > MAX_ROLL_RATIO:
        return False
    eye_mid_x = (lex + rex) * 0.5
    if abs(nx - eye_mid_x) / eye_dx > MAX_YAW_ASYMMETRY_RATIO:
        return False
    eye_to_nose = ny - eye_y_avg
    nose_to_mouth = mouth_y_avg - ny
    if eye_to_nose <= 2.0 or nose_to_mouth <= 2.0:
        return False
    pitch_ratio = eye_to_nose / nose_to_mouth
    if pitch_ratio < MIN_PITCH_RATIO or pitch_ratio > MAX_PITCH_RATIO:
        return False
    if abs(rmx - lmx) < eye_dx * 0.35:
        return False
    return True


def compute_sharpness(crop: np.ndarray) -> float:
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_face_quality(
    crop: np.ndarray,
    det_score: float,
    kps: Optional[np.ndarray],
    bbox: np.ndarray,
    sharpness: Optional[float] = None,
) -> float:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    min_dim = max(0.0, min(x2 - x1, y2 - y1))
    size_score = min(1.0, min_dim / 96.0)
    sharp = compute_sharpness(crop) if sharpness is None else sharpness
    sharp_score = min(1.0, sharp / 120.0)
    det_part = max(0.0, min(1.0, float(det_score)))
    frontal_part = 1.0 if is_frontal_face(kps, bbox) else 0.3
    total = (
        0.35 * det_part
        + 0.25 * size_score
        + 0.25 * sharp_score
        + 0.15 * frontal_part
    )
    return round(float(max(0.0, min(1.0, total))), 3)


def _safe_crop(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    h, w = frame.shape[:2]
    cx1 = max(0, int(x1))
    cy1 = max(0, int(y1))
    cx2 = min(w, int(x2))
    cy2 = min(h, int(y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    return frame[cy1:cy2, cx1:cx2].copy()
