"""GPU detection and safe GPU/CPU configuration for the boosted-tree models.

XGBoost and LightGBM can train on an NVIDIA (CUDA) GPU. Apple-silicon GPUs are
not supported by either library, so on a Mac the models run multi-threaded on
the CPU. Every GPU fit is wrapped so that a failure falls back to the CPU
instead of losing the model.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
from functools import lru_cache
from typing import Any, Callable, Dict, Optional


@lru_cache(maxsize=1)
def detect_gpu() -> Dict[str, Any]:
    info: Dict[str, Any] = {"cuda": False, "name": "", "memory_mb": 0, "note": ""}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            p = subprocess.run(
                [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=8)
            line = (p.stdout or "").strip().splitlines()
            if p.returncode == 0 and line:
                name, _, mem = line[0].partition(",")
                info["cuda"] = True
                info["name"] = name.strip()
                try:
                    info["memory_mb"] = int(float(mem.strip()))
                except ValueError:
                    pass
        except Exception:  # noqa: BLE001
            pass
    if not info["cuda"]:
        if platform.system() == "Darwin":
            info["note"] = ("No NVIDIA GPU. Apple GPUs are not supported by XGBoost / "
                            "LightGBM, so training uses all CPU cores.")
        else:
            info["note"] = "No NVIDIA GPU detected (nvidia-smi not found); using all CPU cores."
    return info


def gpu_status_text() -> str:
    g = detect_gpu()
    if g["cuda"]:
        mem = f", {g['memory_mb']} MB" if g["memory_mb"] else ""
        return f"GPU: {g['name']}{mem} (CUDA) - XGBoost / LightGBM will use it"
    return "GPU: not available - " + g["note"]


def apply_device(model: Any, name: str, want_gpu: bool) -> bool:
    """Set GPU parameters on a model when possible. Returns True if GPU was set."""
    on_gpu = bool(want_gpu and detect_gpu()["cuda"])
    try:
        if name == "XGBoost":
            model.set_params(tree_method="hist", device="cuda" if on_gpu else "cpu")
            return on_gpu
        if name == "LightGBM":
            model.set_params(device_type="gpu" if on_gpu else "cpu")
            return on_gpu
    except Exception:  # noqa: BLE001
        return False
    return False


def force_cpu(estimator: Any) -> None:
    """Switch every XGBoost / LightGBM model inside an estimator to the CPU."""
    try:
        params = estimator.get_params(deep=True)
    except Exception:  # noqa: BLE001
        return
    updates = {}
    for key, value in params.items():
        if key.endswith("device") and value == "cuda":
            updates[key] = "cpu"
        elif key.endswith("device_type") and value == "gpu":
            updates[key] = "cpu"
    if updates:
        try:
            estimator.set_params(**updates)
        except Exception:  # noqa: BLE001
            pass


def uses_gpu(estimator: Any) -> bool:
    try:
        params = estimator.get_params(deep=True)
    except Exception:  # noqa: BLE001
        return False
    return any((k.endswith("device") and v == "cuda") or
               (k.endswith("device_type") and v == "gpu") for k, v in params.items())


def run_with_fallback(fn: Callable[[], Any], estimator: Any,
                      log: Optional[Callable[[str], None]] = None, label: str = "") -> Any:
    """Run fn(); if it fails while the estimator is on the GPU, retry on the CPU."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        if not uses_gpu(estimator):
            raise
        if log:
            log(f"  GPU run failed for {label} ({type(exc).__name__}); retrying on CPU.")
        force_cpu(estimator)
        return fn()
