"""
rag_store.py — Local FAISS Vector RAG Store with Quality-Weighted Prototypes & Backbone Namespaces.

Persists face biometric vectors and identity context completely locally:
    - {data_dir}/identities.json   : identity metadata (label, role, notes, counts)
    - {data_dir}/embeddings.npz    : L2-normalised 512-d vectors per person (N x 512)
    - {data_dir}/weights.npz       : per-sample quality weights (N,)
    - {data_dir}/faces.faiss       : persisted FAISS IndexFlatIP (cosine similarity)
    - {data_dir}/crops/{pid}/1.jpg : JPEG face thumbnails
    - {data_dir}/pending/          : unrecognised frontal face queue for 1-click enroll
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple

import cv2
import faiss
import numpy as np

from face_engine.config import (
    AUTO_LABEL_PREFIX,
    DATA_DIR,
    EMBEDDING_DIM,
    PENDING_QUEUE_MAX,
    PERSON_ID_PREFIX,
    RAG_RETRIEVAL_MODE,
    RECOGNITION_BACKBONE,
)

log = logging.getLogger(__name__)

VALID_RETRIEVAL_MODES = ("exemplar_max", "mean_centroid", "quality_weighted_centroid")


class FaceRAGStore:
    """
    Thread-safe local Vector RAG knowledge base supporting:
      1. Quality-weighted L2-normalized prototype centroids + exemplar search
      2. Backbone-isolated storage namespaces (arcface_r50 vs arcface_mobile vs adaface_ir50)
      3. Multi-sample enrollment, structured metadata, and pending unknowns
    """

    def __init__(
        self,
        data_dir: str = DATA_DIR,
        backbone: str = RECOGNITION_BACKBONE,
        retrieval_mode: str = RAG_RETRIEVAL_MODE,
    ) -> None:
        self._lock = threading.RLock()
        self.data_dir = os.path.abspath(data_dir)
        self.backbone = backbone
        self.retrieval_mode = (
            retrieval_mode if retrieval_mode in VALID_RETRIEVAL_MODES else "quality_weighted_centroid"
        )

        self.identities_path = os.path.join(self.data_dir, "identities.json")
        self.embeddings_path = os.path.join(self.data_dir, "embeddings.npz")
        self.weights_path = os.path.join(self.data_dir, "weights.npz")
        self.faiss_path = os.path.join(self.data_dir, "faces.faiss")
        self.crops_dir = os.path.join(self.data_dir, "crops")
        self.pending_dir = os.path.join(self.data_dir, "pending")
        self.pending_meta_path = os.path.join(self.pending_dir, "pending.json")

        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.crops_dir, exist_ok=True)
        os.makedirs(self.pending_dir, exist_ok=True)

        self._identities: Dict[str, dict] = {}
        self._embeddings: Dict[str, np.ndarray] = {}
        self._weights: Dict[str, np.ndarray] = {}
        self._prototypes: Dict[str, np.ndarray] = {}
        self._pending: Dict[str, dict] = {}
        self._pending_embeddings: Dict[str, np.ndarray] = {}
        self._faiss_index: Optional[faiss.IndexFlatIP] = None
        self._row_to_person: List[str] = []

        self._load_from_disk()

    @classmethod
    def for_backbone(
        cls,
        base_data_dir: str,
        backbone: str,
        retrieval_mode: str = RAG_RETRIEVAL_MODE,
    ) -> "FaceRAGStore":
        """Create/open an isolated RAG namespace for a specific recognition backbone."""
        ns_dir = os.path.join(os.path.abspath(base_data_dir), "backbones", backbone)
        return cls(data_dir=ns_dir, backbone=backbone, retrieval_mode=retrieval_mode)

    # ── Disk Persistence ──────────────────────────────────────────────────────

    def _load_from_disk(self) -> None:
        with self._lock:
            if os.path.exists(self.identities_path):
                try:
                    with open(self.identities_path, "r", encoding="utf-8") as f:
                        self._identities = json.load(f)
                except Exception as exc:
                    log.error("[FaceRAGStore] Failed loading identities.json: %s", exc)
                    self._identities = {}

            if os.path.exists(self.embeddings_path):
                try:
                    with np.load(self.embeddings_path, allow_pickle=False) as npz:
                        for pid in npz.files:
                            if pid in self._identities:
                                arr = npz[pid].astype(np.float32)
                                self._embeddings[pid] = self._l2_normalize(arr)
                except Exception as exc:
                    log.error("[FaceRAGStore] Failed loading embeddings.npz: %s", exc)
                    self._embeddings = {}

            if os.path.exists(self.weights_path):
                try:
                    with np.load(self.weights_path, allow_pickle=False) as npz:
                        for pid in npz.files:
                            if pid in self._embeddings:
                                self._weights[pid] = np.maximum(
                                    0.05, npz[pid].astype(np.float32).reshape(-1)
                                )
                except Exception as exc:
                    log.warning("[FaceRAGStore] Failed loading weights.npz: %s", exc)

            for pid, emb in self._embeddings.items():
                w = self._weights.get(pid)
                if w is None or w.shape[0] != emb.shape[0]:
                    self._weights[pid] = np.ones((emb.shape[0],), dtype=np.float32)

            if os.path.exists(self.pending_meta_path):
                try:
                    with open(self.pending_meta_path, "r", encoding="utf-8") as f:
                        self._pending = json.load(f)
                except Exception as exc:
                    log.warning("[FaceRAGStore] Failed loading pending.json: %s", exc)
                    self._pending = {}

            for req_id in list(self._pending.keys()):
                emb_file = os.path.join(self.pending_dir, f"{req_id}.npy")
                if os.path.exists(emb_file):
                    try:
                        self._pending_embeddings[req_id] = self._l2_normalize(
                            np.load(emb_file).astype(np.float32)
                        )
                    except Exception:
                        self._pending.pop(req_id, None)
                else:
                    self._pending.pop(req_id, None)

            self._rebuild_faiss_index(save_index=True)
            log.info(
                "[FaceRAGStore] (%s/%s) Loaded %d identities (%d FAISS vectors), %d pending.",
                self.backbone,
                self.retrieval_mode,
                len(self._identities),
                self._faiss_index.ntotal if self._faiss_index else 0,
                len(self._pending),
            )

    def _save_identities(self) -> None:
        tmp = self.identities_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._identities, f, indent=2)
        os.replace(tmp, self.identities_path)

    def _save_embeddings(self) -> None:
        tmp_e = self.embeddings_path + ".tmp.npz"
        np.savez_compressed(tmp_e, **self._embeddings)
        os.replace(tmp_e, self.embeddings_path)

        tmp_w = self.weights_path + ".tmp.npz"
        np.savez_compressed(tmp_w, **self._weights)
        os.replace(tmp_w, self.weights_path)

    def _save_pending_meta(self) -> None:
        tmp = self.pending_meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._pending, f, indent=2)
        os.replace(tmp, self.pending_meta_path)

    def set_retrieval_mode(self, mode: str) -> str:
        if mode not in VALID_RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Valid: {VALID_RETRIEVAL_MODES}")
        with self._lock:
            self.retrieval_mode = mode
            self._rebuild_faiss_index(save_index=True)
        return self.retrieval_mode

    @staticmethod
    def compute_prototype(
        emb_matrix: np.ndarray,
        weights: Optional[np.ndarray] = None,
        weighted: bool = True,
    ) -> np.ndarray:
        """Compute L2-normalized centroid prototype (weighted or unweighted mean)."""
        normed = FaceRAGStore._l2_normalize(emb_matrix)
        if not weighted or weights is None or weights.shape[0] != normed.shape[0]:
            proto = np.mean(normed, axis=0)
        else:
            w = np.maximum(0.05, weights.astype(np.float32).reshape(-1, 1))
            proto = np.sum(normed * w, axis=0)
        p_norm = float(np.linalg.norm(proto))
        return (proto / p_norm).astype(np.float32) if p_norm > 0 else proto.astype(np.float32)

    def _rebuild_faiss_index(self, save_index: bool = True) -> None:
        self._faiss_index = faiss.IndexFlatIP(EMBEDDING_DIM)
        self._row_to_person = []
        self._prototypes = {}
        all_vecs = []

        for pid, emb_matrix in self._embeddings.items():
            if emb_matrix.size == 0:
                continue
            weights = self._weights.get(pid)
            weighted_proto = self.compute_prototype(emb_matrix, weights=weights, weighted=True)
            self._prototypes[pid] = weighted_proto

            if self.retrieval_mode == "exemplar_max":
                for _ in range(emb_matrix.shape[0]):
                    self._row_to_person.append(pid)
                all_vecs.append(emb_matrix)
            elif self.retrieval_mode == "mean_centroid":
                mean_proto = self.compute_prototype(emb_matrix, weights=None, weighted=False)
                self._row_to_person.append(pid)
                all_vecs.append(mean_proto.reshape(1, -1))
            else:
                # quality_weighted_centroid
                self._row_to_person.append(pid)
                all_vecs.append(weighted_proto.reshape(1, -1))

        if all_vecs:
            matrix = np.vstack(all_vecs).astype(np.float32)
            self._faiss_index.add(matrix)
        if save_index:
            try:
                faiss.write_index(self._faiss_index, self.faiss_path)
            except Exception as exc:
                log.warning("[FaceRAGStore] Could not write faces.faiss: %s", exc)

    # ── Identity Management ───────────────────────────────────────────────────

    def _next_person_id(self) -> str:
        nums = [
            int(k[len(PERSON_ID_PREFIX):])
            for k in self._identities
            if k.startswith(PERSON_ID_PREFIX) and k[len(PERSON_ID_PREFIX):].isdigit()
        ]
        return f"{PERSON_ID_PREFIX}{(max(nums) + 1) if nums else 1:06d}"

    def _next_auto_label(self) -> str:
        prefix = f"{AUTO_LABEL_PREFIX}_"
        nums = []
        for meta in self._identities.values():
            lbl = meta.get("label", "")
            if lbl.startswith(prefix):
                suffix = lbl[len(prefix):]
                if suffix.isdigit():
                    nums.append(int(suffix))
        return f"{prefix}{(max(nums) + 1) if nums else 1:03d}"

    def add_identity(
        self,
        embeddings: np.ndarray,
        label: Optional[str] = None,
        face_crops: Optional[List[np.ndarray]] = None,
        role: str = "",
        notes: str = "",
        quality_weights: Optional[np.ndarray] = None,
    ) -> str:
        """Enroll a new person into the FAISS Vector RAG store."""
        with self._lock:
            pid = self._next_person_id()
            clean_label = (label or "").strip()
            final_label = clean_label if clean_label else self._next_auto_label()
            normed = self._l2_normalize(embeddings)
            n_vecs = int(normed.shape[0])

            if quality_weights is not None and len(quality_weights) == n_vecs:
                w = np.maximum(0.05, np.asarray(quality_weights, dtype=np.float32).reshape(-1))
            else:
                w = np.ones((n_vecs,), dtype=np.float32)

            now = time.time()
            self._identities[pid] = {
                "person_id": pid,
                "label": final_label,
                "named": bool(clean_label),
                "role": role.strip(),
                "notes": notes.strip(),
                "backbone": self.backbone,
                "created_at": now,
                "last_seen": now,
                "face_count": n_vecs,
                "sample_count": n_vecs,
                "mean_quality": round(float(np.mean(w)), 3),
                "crop_count": 0,
                "appearances": 0,
            }
            self._embeddings[pid] = normed
            self._weights[pid] = w

            if face_crops:
                saved_crops = self._save_crops(pid, face_crops)
                self._identities[pid]["crop_count"] = saved_crops

            self._save_identities()
            self._save_embeddings()
            self._rebuild_faiss_index()
            log.info("[FaceRAGStore] Enrolled %s ('%s', %d samples).", pid, final_label, n_vecs)
            return pid

    def append_embeddings(
        self,
        person_id: str,
        new_embeddings: np.ndarray,
        face_crops: Optional[List[np.ndarray]] = None,
        quality_weights: Optional[np.ndarray] = None,
    ) -> bool:
        """Add extra face angle embeddings/crops and recompute the quality-weighted prototype."""
        with self._lock:
            if person_id not in self._identities:
                return False
            normed = self._l2_normalize(new_embeddings)
            n_new = int(normed.shape[0])
            if quality_weights is not None and len(quality_weights) == n_new:
                new_w = np.maximum(0.05, np.asarray(quality_weights, dtype=np.float32).reshape(-1))
            else:
                new_w = np.ones((n_new,), dtype=np.float32)

            existing = self._embeddings.get(person_id)
            existing_w = self._weights.get(person_id)
            combined = normed if existing is None else np.vstack([existing, normed])
            combined_w = new_w if existing_w is None else np.concatenate([existing_w, new_w])

            if combined.shape[0] > 25:
                combined = combined[-25:]
                combined_w = combined_w[-25:]

            self._embeddings[person_id] = combined
            self._weights[person_id] = combined_w
            self._identities[person_id]["face_count"] = int(combined.shape[0])
            self._identities[person_id]["sample_count"] = int(combined.shape[0])
            self._identities[person_id]["mean_quality"] = round(float(np.mean(combined_w)), 3)
            if face_crops:
                self._identities[person_id]["crop_count"] = self._save_crops(person_id, face_crops)

            self._save_identities()
            self._save_embeddings()
            self._rebuild_faiss_index()
            return True

    def get_prototype(self, person_id: str) -> Optional[np.ndarray]:
        with self._lock:
            p = self._prototypes.get(person_id)
            return p.copy() if p is not None else None

    def update_identity(
        self,
        person_id: str,
        label: Optional[str] = None,
        role: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Optional[dict]:
        with self._lock:
            meta = self._identities.get(person_id)
            if not meta:
                return None
            if label is not None and label.strip():
                meta["label"] = label.strip()
                meta["named"] = True
            if role is not None:
                meta["role"] = role.strip()
            if notes is not None:
                meta["notes"] = notes.strip()
            self._save_identities()
            return dict(meta)

    def rename_identity(self, person_id: str, new_label: str) -> bool:
        return self.update_identity(person_id, label=new_label) is not None

    def record_appearance(self, person_id: str) -> None:
        with self._lock:
            meta = self._identities.get(person_id)
            if not meta:
                return
            meta["appearances"] = int(meta.get("appearances", 0)) + 1
            meta["last_seen"] = time.time()
            self._save_identities()

    def delete_identity(self, person_id: str) -> bool:
        with self._lock:
            if person_id not in self._identities:
                return False
            self._identities.pop(person_id, None)
            self._embeddings.pop(person_id, None)
            self._weights.pop(person_id, None)
            self._prototypes.pop(person_id, None)
            crop_folder = os.path.join(self.crops_dir, person_id)
            if os.path.isdir(crop_folder):
                shutil.rmtree(crop_folder, ignore_errors=True)
            self._save_identities()
            self._save_embeddings()
            self._rebuild_faiss_index()
            log.info("[FaceRAGStore] Deleted identity %s.", person_id)
            return True

    def get_identity(self, person_id: str) -> Optional[dict]:
        with self._lock:
            meta = self._identities.get(person_id)
            return dict(meta) if meta else None

    def list_identities(self) -> List[dict]:
        with self._lock:
            items = []
            for pid, meta in self._identities.items():
                entry = dict(meta)
                entry["person_id"] = pid
                entry["sample_count"] = entry.get("sample_count", entry.get("face_count", 1))
                entry["retrieval_mode"] = self.retrieval_mode
                entry["thumbnail_url"] = self.get_thumbnail_url(pid)
                items.append(entry)
            items.sort(key=lambda x: x.get("created_at", 0.0), reverse=True)
            return items

    def get_thumbnail_url(self, person_id: str) -> Optional[str]:
        crop_path = os.path.join(self.crops_dir, person_id, "1.jpg")
        if os.path.exists(crop_path):
            return f"/api/identities/{person_id}/image/1"
        return None

    def get_crop_path(self, person_id: str, index: int = 1) -> Optional[str]:
        safe_idx = max(1, int(index))
        path = os.path.join(self.crops_dir, person_id, f"{safe_idx}.jpg")
        return path if os.path.exists(path) else None

    def _save_crops(self, person_id: str, crops: List[np.ndarray]) -> int:
        folder = os.path.join(self.crops_dir, person_id)
        os.makedirs(folder, exist_ok=True)
        existing = [f for f in os.listdir(folder) if f.endswith(".jpg")]
        next_idx = len(existing) + 1
        for crop in crops:
            if crop is None or crop.size == 0:
                continue
            out_path = os.path.join(folder, f"{next_idx}.jpg")
            cv2.imwrite(out_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            next_idx += 1
        return next_idx - 1

    # ── Vector RAG Search ─────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """Return [(person_id, label, cosine_score), ...] sorted highest-first."""
        with self._lock:
            if self._faiss_index is None or self._faiss_index.ntotal == 0:
                return []
            q = self._l2_normalize(query_embedding.reshape(1, -1)).astype(np.float32)
            k = min(max(top_k * 3, top_k), self._faiss_index.ntotal)
            scores, indices = self._faiss_index.search(q, k)

            person_best: Dict[str, float] = {}
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._row_to_person):
                    continue
                pid = self._row_to_person[idx]
                s_val = float(score)
                if pid not in person_best or s_val > person_best[pid]:
                    person_best[pid] = s_val

            ranked = sorted(person_best.items(), key=lambda item: item[1], reverse=True)[:top_k]
            return [
                (pid, self._identities.get(pid, {}).get("label", pid), score)
                for pid, score in ranked
            ]

    def rag_retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        """Rich Vector RAG retrieval returning similarity scores + full identity context."""
        hits = self.search(query_embedding, top_k=top_k)
        enriched = []
        for pid, label, score in hits:
            meta = self.get_identity(pid) or {}
            enriched.append(
                {
                    "person_id": pid,
                    "label": label,
                    "similarity": round(float(score), 4),
                    "role": meta.get("role", ""),
                    "notes": meta.get("notes", ""),
                    "face_count": meta.get("face_count", 0),
                    "sample_count": meta.get("sample_count", meta.get("face_count", 0)),
                    "appearances": meta.get("appearances", 0),
                    "thumbnail_url": self.get_thumbnail_url(pid),
                }
            )
        return enriched

    # ── Pending Unknown Face Queue ────────────────────────────────────────────

    def add_pending(self, embeddings: np.ndarray, crops: List[np.ndarray]) -> str:
        with self._lock:
            req_id = f"unk_{uuid.uuid4().hex[:8]}"
            normed = self._l2_normalize(embeddings)
            np.save(os.path.join(self.pending_dir, f"{req_id}.npy"), normed)

            saved_crops = 0
            for idx, crop in enumerate(crops[:3], start=1):
                if crop is None or crop.size == 0:
                    continue
                cv2.imwrite(
                    os.path.join(self.pending_dir, f"{req_id}_{idx}.jpg"),
                    crop,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                )
                saved_crops += 1

            self._pending[req_id] = {
                "req_id": req_id,
                "timestamp": time.time(),
                "crop_count": saved_crops,
                "vector_count": int(normed.shape[0]),
            }
            self._pending_embeddings[req_id] = normed
            self._prune_pending()
            self._save_pending_meta()
            return req_id

    def search_pending(self, query_embedding: np.ndarray, threshold: float = 0.38) -> List[Tuple[str, float]]:
        with self._lock:
            if not self._pending_embeddings:
                return []
            q = self._l2_normalize(query_embedding.reshape(1, -1)).astype(np.float32)
            matches: List[Tuple[str, float]] = []
            for req_id, embs in self._pending_embeddings.items():
                scores = np.dot(embs, q.T).flatten()
                best = float(np.max(scores)) if scores.size else 0.0
                if best >= threshold:
                    matches.append((req_id, best))
            matches.sort(key=lambda x: x[1], reverse=True)
            return matches

    def append_to_pending(self, req_id: str, new_embeddings: np.ndarray, new_crops: List[np.ndarray]) -> bool:
        with self._lock:
            meta = self._pending.get(req_id)
            if not meta:
                return False
            normed = self._l2_normalize(new_embeddings)
            existing = self._pending_embeddings.get(req_id)
            combined = normed if existing is None else np.vstack([existing, normed])
            if combined.shape[0] > 12:
                combined = combined[-12:]
            self._pending_embeddings[req_id] = combined
            np.save(os.path.join(self.pending_dir, f"{req_id}.npy"), combined)

            cur_crops = int(meta.get("crop_count", 0))
            if cur_crops < 3:
                for crop in new_crops[: 3 - cur_crops]:
                    if crop is None or crop.size == 0:
                        continue
                    cur_crops += 1
                    cv2.imwrite(
                        os.path.join(self.pending_dir, f"{req_id}_{cur_crops}.jpg"),
                        crop,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                    )
            meta["crop_count"] = cur_crops
            meta["vector_count"] = int(combined.shape[0])
            meta["timestamp"] = time.time()
            self._save_pending_meta()
            return True

    def list_pending(self) -> List[dict]:
        with self._lock:
            items = []
            for req_id, meta in self._pending.items():
                entry = dict(meta)
                entry["thumbnail_url"] = f"/api/pending/{req_id}/image"
                items.append(entry)
            items.sort(key=lambda x: x.get("timestamp", 0.0), reverse=True)
            return items

    def get_pending_crop_path(self, req_id: str) -> Optional[str]:
        path = os.path.join(self.pending_dir, f"{req_id}_1.jpg")
        return path if os.path.exists(path) else None

    def approve_pending(self, req_id: str, label: str, role: str = "", notes: str = "") -> Optional[str]:
        with self._lock:
            meta = self._pending.get(req_id)
            embs = self._pending_embeddings.get(req_id)
            if not meta or embs is None:
                return None
            crops = []
            for idx in range(1, int(meta.get("crop_count", 0)) + 1):
                p = os.path.join(self.pending_dir, f"{req_id}_{idx}.jpg")
                if os.path.exists(p):
                    img = cv2.imread(p)
                    if img is not None:
                        crops.append(img)
            pid = self.add_identity(embeddings=embs, label=label, face_crops=crops, role=role, notes=notes)
            self.reject_pending(req_id)
            return pid

    def reject_pending(self, req_id: str) -> bool:
        with self._lock:
            if req_id not in self._pending:
                return False
            meta = self._pending.pop(req_id)
            self._pending_embeddings.pop(req_id, None)
            npy_path = os.path.join(self.pending_dir, f"{req_id}.npy")
            if os.path.exists(npy_path):
                os.remove(npy_path)
            for idx in range(1, int(meta.get("crop_count", 0)) + 2):
                p = os.path.join(self.pending_dir, f"{req_id}_{idx}.jpg")
                if os.path.exists(p):
                    os.remove(p)
            self._save_pending_meta()
            return True

    def _prune_pending(self) -> None:
        if len(self._pending) <= PENDING_QUEUE_MAX:
            return
        ordered = sorted(self._pending.values(), key=lambda x: x.get("timestamp", 0.0))
        for item in ordered[: len(self._pending) - PENDING_QUEUE_MAX]:
            self.reject_pending(item["req_id"])

    # ── Stats & Helpers ───────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        with self._lock:
            named = sum(1 for v in self._identities.values() if v.get("named"))
            total_samples = sum(int(e.shape[0]) for e in self._embeddings.values())
            return {
                "total_identities": len(self._identities),
                "named_count": named,
                "unnamed_count": len(self._identities) - named,
                "total_samples": total_samples,
                "faiss_vectors": self._faiss_index.ntotal if self._faiss_index else 0,
                "pending_count": len(self._pending),
                "backbone": self.backbone,
                "retrieval_mode": self.retrieval_mode,
                "index_type": f"FAISS IndexFlatIP ({self.retrieval_mode})",
                "embedding_dim": EMBEDDING_DIM,
            }

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (x / norms).astype(np.float32)
