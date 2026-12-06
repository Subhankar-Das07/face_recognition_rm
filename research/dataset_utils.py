"""
dataset_utils.py — Labeled dataset loader, LFW sample downloader, and degradation suite.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_engine.config import RESEARCH_DIR
from face_engine.embedder import FaceEmbedder, align_face_112, compute_sharpness, is_frontal_face

log = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = os.path.join(RESEARCH_DIR, "dataset")
DEFAULT_SPOOF_DIR = os.path.join(RESEARCH_DIR, "spoof_dataset")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

DEGRADATIONS = (
    "clean",
    "low_res_32",
    "blur_sigma2",
    "blur_sigma4",
    "low_light",
    "occlusion",
)


@dataclass
class FaceSample:
    person: str
    path: str
    image_bgr: np.ndarray
    aligned_112: np.ndarray
    bbox: np.ndarray
    kps: np.ndarray
    det_score: float
    pose_ok: bool
    laplacian_var: float


def ensure_lfw_sample_dataset(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    min_faces_per_person: int = 12,
    max_identities: int = 10,
    max_per_person: int = 10,
) -> Path:
    """
    Download LFW subset via sklearn.datasets.fetch_lfw_people and export as JPEG files
    under research/dataset/<person_name>/*.jpg with mild border padding so SCRFD detects
    full facial landmarks cleanly.
    """
    from sklearn.datasets import fetch_lfw_people

    out_root = Path(dataset_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    existing_dirs = [
        d for d in out_root.iterdir()
        if d.is_dir() and any(f.suffix.lower() in IMAGE_EXTS for f in d.iterdir())
    ]
    if len(existing_dirs) >= max_identities:
        log.info("[Dataset] Using existing %d identities in %s", len(existing_dirs), out_root)
        return out_root

    log.info("[Dataset] Fetching LFW sample people via scikit-learn...")
    sklearn_cache = os.path.join(RESEARCH_DIR, "_cache")
    os.makedirs(sklearn_cache, exist_ok=True)
    lfw = fetch_lfw_people(
        data_home=sklearn_cache,
        min_faces_per_person=min_faces_per_person,
        resize=1.0,
        color=True,
        funneled=True,
    )
    images = lfw.images
    targets = lfw.target
    names = lfw.target_names

    # Sort identities by sample count descending and keep top max_identities
    counts = np.bincount(targets)
    top_ids = np.argsort(-counts)[:max_identities]

    saved_people = 0
    for tid in top_ids:
        raw_name = str(names[tid]).strip().replace(" ", "_")
        pdir = out_root / raw_name
        pdir.mkdir(parents=True, exist_ok=True)
        idxs = np.where(targets == tid)[0][:max_per_person]
        for j, img_idx in enumerate(idxs):
            rgb = images[img_idx]
            if rgb.dtype != np.uint8:
                rgb_u8 = np.clip(rgb * (255.0 if rgb.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
            else:
                rgb_u8 = rgb
            bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            # Upscale + neutral border so SCRFD sees full face context cleanly
            bgr_up = cv2.resize(bgr, (188, 250), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(
                bgr_up, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=(120, 120, 120)
            )
            cv2.imwrite(str(pdir / f"{raw_name}_{j+1:03d}.jpg"), padded, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved_people += 1

    log.info("[Dataset] Exported %d identities to %s", saved_people, out_root)
    return out_root


def load_labeled_samples(
    embedder: FaceEmbedder,
    dataset_dir: str = DEFAULT_DATASET_DIR,
    max_identities: Optional[int] = None,
    max_per_person: Optional[int] = None,
) -> Dict[str, List[FaceSample]]:
    """Load images from dataset/<person>/*.jpg and run SCRFD detection + 112x112 alignment."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}. Pass --download-sample or add <person>/*.jpg folders."
        )

    person_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if max_identities is not None:
        person_dirs = person_dirs[:max_identities]

    dataset: Dict[str, List[FaceSample]] = {}
    for pdir in person_dirs:
        files = sorted(f for f in pdir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if max_per_person is not None:
            files = files[:max_per_person]
        samples: List[FaceSample] = []
        for fpath in files:
            img = cv2.imread(str(fpath))
            if img is None:
                continue
            faces = embedder.detect_faces(img, det_threshold=0.25)
            if not faces:
                continue
            best = max(faces, key=lambda fr: (fr.bbox[2] - fr.bbox[0]) * (fr.bbox[3] - fr.bbox[1]))
            if best.kps is None:
                continue
            aligned = best.aligned_crop if best.aligned_crop is not None else align_face_112(img, best.kps)
            samples.append(
                FaceSample(
                    person=pdir.name,
                    path=str(fpath),
                    image_bgr=img,
                    aligned_112=aligned,
                    bbox=best.bbox,
                    kps=best.kps,
                    det_score=float(best.score),
                    pose_ok=bool(best.is_frontal),
                    laplacian_var=float(compute_sharpness(aligned)),
                )
            )
        if len(samples) >= 2:
            dataset[pdir.name] = samples

    return dataset


def apply_degradation_112(aligned_bgr: np.ndarray, kind: str, seed: int = 42) -> np.ndarray:
    """Apply controlled domain shifts directly to a 112x112 aligned BGR face crop."""
    img = aligned_bgr.copy()
    if kind == "clean":
        return img
    if kind == "low_res_32":
        small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (112, 112), interpolation=cv2.INTER_CUBIC)
    if kind == "blur_sigma2":
        return cv2.GaussianBlur(img, (9, 9), sigmaX=2.0)
    if kind == "blur_sigma4":
        return cv2.GaussianBlur(img, (15, 15), sigmaX=4.0)
    if kind == "low_light":
        norm = np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)
        dark = np.power(norm, 2.5) * 255.0
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 8.0, size=dark.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)
    if kind == "occlusion":
        # Synthetic lower-face mask covering mouth & chin (rows 68..112)
        cv2.rectangle(img, (10, 68), (102, 112), (45, 55, 72), -1)
        return img
    raise ValueError(f"Unknown degradation kind: {kind}")
