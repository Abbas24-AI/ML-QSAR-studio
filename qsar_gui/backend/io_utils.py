"""Small file helpers."""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict

import joblib


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _clean(obj: Any) -> Any:
    """Make an object JSON-safe (NaN/inf -> null, numpy -> python)."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            obj = obj.item()
        elif isinstance(obj, np.ndarray):
            obj = obj.tolist()
    except Exception:  # noqa: BLE001
        pass
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_model(path: str, model: Any) -> None:
    joblib.dump(model, path)


def load_model(path: str) -> Any:
    return joblib.load(path)
