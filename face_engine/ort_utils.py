"""
ort_utils.py — ONNX Runtime hardware auto-detection and SessionOptions tuning.

Priority order for Execution Providers:
    CUDAExecutionProvider -> OpenVINOExecutionProvider -> CPUExecutionProvider

Physical core count is detected dynamically (never hardcoded) and can be
overridden via FACE_ORT_THREADS or FACE_ORT_PROVIDER.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import onnxruntime as ort

log = logging.getLogger(__name__)


def detect_physical_cores() -> int:
    """Return physical CPU core count (or FACE_ORT_THREADS override)."""
    env_threads = os.environ.get("FACE_ORT_THREADS")
    if env_threads and env_threads.isdigit() and int(env_threads) > 0:
        return int(env_threads)

    # Linux /proc/cpuinfo physical core parsing
    try:
        physical_ids = set()
        phys_id = None
        core_id = None
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if phys_id is not None and core_id is not None:
                        physical_ids.add((phys_id, core_id))
                    phys_id = None
                    core_id = None
                    continue
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()
        if phys_id is not None and core_id is not None:
            physical_ids.add((phys_id, core_id))
        if physical_ids:
            return len(physical_ids)
    except Exception:
        pass

    logical = os.cpu_count() or 4
    return max(1, logical // 2 if logical > 2 else logical)


def get_execution_providers() -> List[str]:
    """Select available ONNX Runtime Execution Providers in priority order."""
    available = ort.get_available_providers()
    forced = os.environ.get("FACE_ORT_PROVIDER", "").strip()
    if forced and forced in available:
        if forced != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
            return [forced, "CPUExecutionProvider"]
        return [forced]

    priority = [
        "CUDAExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in priority if p in available]
    return selected or list(available)


def build_session_options(num_threads: Optional[int] = None) -> ort.SessionOptions:
    """Create tuned ONNX Runtime SessionOptions for low-latency inference."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    threads = num_threads if num_threads and num_threads > 0 else detect_physical_cores()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts


def create_ort_session(
    model_path: str,
    providers: Optional[List[str]] = None,
    num_threads: Optional[int] = None,
) -> Tuple[ort.InferenceSession, str]:
    """Load an ONNX model with tuned SessionOptions and auto-detected providers."""
    selected_providers = providers or get_execution_providers()
    opts = build_session_options(num_threads=num_threads)
    session = ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=selected_providers,
    )
    active = session.get_providers()
    primary = active[0] if active else "CPUExecutionProvider"
    log.info(
        "[ORT] Loaded %s | provider=%s | intra_threads=%d",
        os.path.basename(model_path),
        primary,
        opts.intra_op_num_threads,
    )
    return session, primary
