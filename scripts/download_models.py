"""
download_models.py — Download, cache, and validate ONNX models into ./models/.

Models managed:
    Core (Phase 1):
      - buffalo_l : SCRFD det_10g.onnx + ArcFace w600k_r50.onnx
      - buffalo_s : SCRFD det_500m.onnx + ArcFace MobileFaceNet w600k_mbf.onnx
    Optional Research & Phase 2 ONNX Weights:
      - liveness  : MiniFASNetV2.onnx (Silent-Face-Anti-Spoofing)
      - fiqa      : ediffiqa_t.onnx (eDifFIQA-T neural face quality)
      - adaface   : adaface_ir50.onnx (AdaFace IR-50 MS1MV2)

Usage:
    python scripts/download_models.py --status
    python scripts/download_models.py --models core
    python scripts/download_models.py --models all
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from face_engine.config import MODELS_CACHE_DIR


MODEL_REGISTRY: Dict[str, dict] = {
    "buffalo_l": {
        "kind": "zip_pack",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        "dir": "buffalo_l",
        "expected_files": ["det_10g.onnx", "w600k_r50.onnx"],
    },
    "buffalo_s": {
        "kind": "zip_pack",
        "url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
        "dir": "buffalo_s",
        "expected_files": ["det_500m.onnx", "w600k_mbf.onnx"],
    },
    "liveness": {
        "kind": "single_onnx",
        "urls": [
            "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
            "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/MiniFASNetV2.onnx",
            "https://huggingface.co/danelcsb/face/resolve/main/minifasnet_v2.onnx",
        ],
        "rel_path": os.path.join("liveness", "MiniFASNetV2.onnx"),
    },
    "fiqa": {
        "kind": "single_onnx",
        "urls": [
            "https://huggingface.co/mediainbox/ediffiqa/resolve/main/ediffiqa_t.onnx",
            "https://huggingface.co/opencv/face_image_quality_assessment_ediffiqa/resolve/main/ediffiqa_tiny_jun2024.onnx",
        ],
        "rel_path": os.path.join("fiqa", "ediffiqa_t.onnx"),
    },
    "adaface": {
        "kind": "single_onnx",
        "urls": [
            "https://github.com/yakhyo/adaface-onnx/releases/download/weights/adaface_ir50_ms1mv2.onnx",
            "https://huggingface.co/globalnebula/adaface-ir50-ms1mv2-onnx/resolve/main/adaface_ir50_ms1mv2.onnx",
            "https://huggingface.co/datnt114/adaface-onnx/resolve/main/ir50.onnx",
        ],
        "rel_path": os.path.join("adaface", "adaface_ir50.onnx"),
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "face-recognition-lab/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1024 * 256):
            out.write(chunk)
    os.replace(tmp, dest)


def validate_onnx(path: Path) -> dict:
    """Inspect ONNX graph and return input/output tensor metadata."""
    import onnx
    import onnxruntime as ort
    from face_engine.ort_utils import create_ort_session

    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)

    sess, provider = create_ort_session(str(path))
    inputs = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
    outputs = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
    return {
        "valid": True,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "sha256_short": sha256_file(path)[:16],
        "provider": provider,
        "inputs": inputs,
        "outputs": outputs,
    }


def download_pack(name: str, models_dir: Path) -> bool:
    spec = MODEL_REGISTRY[name]
    if spec["kind"] == "zip_pack":
        pack_dir = models_dir / spec["dir"]
        if all((pack_dir / f).exists() for f in spec["expected_files"]):
            print(f"[OK] {name} already cached in {pack_dir}")
            return True
        zip_path = models_dir / f"{name}.zip"
        print(f"[DL] Downloading {name} from {spec['url']} ...")
        _download_file(spec["url"], zip_path)
        pack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(pack_dir)
        zip_path.unlink(missing_ok=True)
        # Flatten nested subdir if zip contained one
        for f in spec["expected_files"]:
            if not (pack_dir / f).exists():
                nested = list(pack_dir.rglob(f))
                if nested:
                    os.replace(nested[0], pack_dir / f)
        for f in spec["expected_files"]:
            p = pack_dir / f
            if not p.exists():
                raise RuntimeError(f"Expected {f} missing after extracting {name}")
            info = validate_onnx(p)
            print(f"[OK] {name}/{f} validated ({info['size_mb']} MB, sha256={info['sha256_short']}...)")
        return True

    dest = models_dir / spec["rel_path"]
    if dest.exists():
        print(f"[OK] {name} already cached at {dest}")
        return True
    last_err: Optional[Exception] = None
    for url in spec["urls"]:
        try:
            print(f"[DL] Downloading {name} from {url} ...")
            _download_file(url, dest)
            info = validate_onnx(dest)
            print(f"[OK] {name} validated ({info['size_mb']} MB, sha256={info['sha256_short']}...)")
            return True
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            print(f"[WARN] Mirror failed for {name}: {exc}")
    print(f"[ERR] Failed downloading {name}: {last_err}")
    return False


def print_status(models_dir: Path) -> None:
    from face_engine.ort_utils import detect_physical_cores, get_execution_providers

    print(f"Models Cache Dir : {models_dir}")
    print(f"Physical Cores   : {detect_physical_cores()}")
    print(f"ORT Providers    : {get_execution_providers()}")
    print("-" * 72)

    onnx_files: List[tuple] = []
    for name, spec in MODEL_REGISTRY.items():
        if spec["kind"] == "zip_pack":
            for fname in spec["expected_files"]:
                p = models_dir / spec["dir"] / fname
                onnx_files.append((f"{name}/{fname}", p))
        else:
            p = models_dir / spec["rel_path"]
            onnx_files.append((name, p))

    for label, path in onnx_files:
        if not path.exists():
            print(f"{label:<28} | MISSING ({path})")
            continue
        try:
            info = validate_onnx(path)
            in_str = ", ".join(f"{i['name']}:{i['shape']}" for i in info["inputs"])
            out_str = ", ".join(f"{o['name']}:{o['shape']}" for o in info["outputs"][:3])
            if len(info["outputs"]) > 3:
                out_str += f" (+{len(info['outputs']) - 3} more)"
            print(
                f"{label:<28} | OK | {info['size_mb']:>6.2f} MB | {info['provider']} | "
                f"in=[{in_str}] | out=[{out_str}]"
            )
        except Exception as exc:
            print(f"{label:<28} | INVALID ({exc})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Manage ONNX model weights for Face Recognition Lab.")
    parser.add_argument("--status", action="store_true", help="Inspect cached ONNX models and tensor shapes.")
    parser.add_argument(
        "--models",
        choices=["core", "all", "buffalo_l", "buffalo_s", "liveness", "fiqa", "adaface"],
        help="Download selected model group.",
    )
    args = parser.parse_args()
    models_dir = Path(MODELS_CACHE_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)

    if args.status or not args.models:
        print_status(models_dir)
        return 0

    targets = (
        ["buffalo_l"]
        if args.models == "core"
        else list(MODEL_REGISTRY.keys())
        if args.models == "all"
        else [args.models]
    )
    ok_all = True
    for t in targets:
        ok = download_pack(t, models_dir)
        ok_all = ok_all and ok
    print_status(models_dir)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
