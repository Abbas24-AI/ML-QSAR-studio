"""Prediction for new molecules with a saved model bundle (best_model.pkl)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import data as D
from . import features as F
from . import validation as V
from .io_utils import load_model


def predict_from_smiles(model_path: str, smiles: List[str],
                        ids: Optional[List[str]] = None) -> pd.DataFrame:
    bundle = load_model(model_path)
    if not isinstance(bundle, dict) or "recipe" not in bundle or "FP" not in bundle["recipe"]:
        raise RuntimeError("This model was not made by this version of ML-QSAR Studio. Train a "
                           "model with this version and select its best_model.pkl.")
    p_label = bundle.get("p_label", "pActivity")
    thr = bundle["thresholds"]
    out = pd.DataFrame({"compound_id": ids if ids else [f"MOL_{i + 1:04d}" for i in range(len(smiles))],
                        "input_smiles": smiles})
    can, mols = [], []
    for s in smiles:
        c, m = D.standardise_smiles(str(s))
        can.append(c)
        mols.append(m)
    valid = np.array([m is not None for m in mols])
    out["smiles"] = can
    out["valid"] = valid
    if not valid.any():
        return out
    vm = [m for m in mols if m is not None]

    need = set()
    for part in ("regression", "classification"):
        if bundle.get(part):
            need.update(bundle[part]["feature_set"].split("+"))
    blocks = F.build_blocks(vm, bundle["recipe"], need=sorted(need))

    def add_domain(part: Dict[str, Any], X: np.ndarray) -> None:
        fl = V.domain_flags(part["pipeline"], part["ad"], vm, X)
        out.loc[valid, "similarity_to_training"] = fl["similarity"]
        out.loc[valid, "leverage"] = fl["leverage"]
        out["domain"] = None
        out.loc[valid, "domain"] = fl["domain"]

    reg = bundle.get("regression")
    if reg:
        X, _ = F.assemble(blocks, reg["feature_set"])
        p = np.asarray(reg["pipeline"].predict(X)).ravel()
        q = float(reg.get("conformal_q90", np.nan))
        col = f"pred_{p_label}"
        out[col] = np.nan
        out.loc[valid, col] = p
        out.loc[valid, "pred_value_nM"] = 10.0 ** (9.0 - p)
        out.loc[valid, "PI90_low"] = p - q
        out.loc[valid, "PI90_high"] = p + q
        cls = np.where(p >= thr["active_p"], "active",
                       np.where(p <= thr["inactive_p"], "inactive", "intermediate"))
        out["class_from_value"] = None
        out.loc[valid, "class_from_value"] = cls
        add_domain(reg, X)
    clf = bundle.get("classification")
    if clf:
        X, _ = F.assemble(blocks, clf["feature_set"])
        prob = np.asarray(clf["pipeline"].predict_proba(X))[:, 1]
        out.loc[valid, "prob_active"] = prob
        out["class_from_classifier"] = None
        out.loc[valid, "class_from_classifier"] = np.where(prob >= 0.5, "active", "inactive")
        if not reg:
            add_domain(clf, X)
    front = [c for c in ("compound_id", "valid", "domain") if c in out.columns]
    return out[front + [c for c in out.columns if c not in front]]


def describe_bundle(model_path: str) -> Dict[str, Any]:
    b = load_model(model_path)
    info = {"p_label": b.get("p_label"), "thresholds": b.get("thresholds"),
            "version": b.get("app_version")}
    for part in ("regression", "classification"):
        if b.get(part):
            info[part] = {"model": b[part]["model"], "feature_set": b[part]["feature_set"]}
    return info
