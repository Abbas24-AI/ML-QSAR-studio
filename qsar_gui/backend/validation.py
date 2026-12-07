"""Splitting and model-trust checks: scaffold split, conformal intervals,
applicability domain and Y-scrambling."""
from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict, train_test_split


def scaffold_of(smiles: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except Exception:  # noqa: BLE001
        return ""


def scaffold_split(smiles: List[str], test_size: float, seed: int = 42,
                   y_class: Optional[np.ndarray] = None
                   ) -> Tuple[np.ndarray, np.ndarray, str]:
    """Bemis-Murcko scaffold split: whole scaffold families go to one side, the
    largest families to training, so test compounds have scaffolds the model has
    not seen. Falls back to a (stratified) random split when a scaffold split
    cannot give a usable test set. Returns (train_idx, test_idx, method)."""
    n = len(smiles)
    groups: Dict[str, List[int]] = {}
    for i, smi in enumerate(smiles):
        scaf = scaffold_of(smi)
        groups.setdefault(scaf if scaf else f"__acyclic_{i}", []).append(i)
    rng = np.random.default_rng(seed)
    keys = list(groups)
    rng.shuffle(keys)                                   # random tie-break, reproducible
    ordered = sorted(keys, key=lambda k: len(groups[k]), reverse=True)
    n_train_target = int(round(n * (1.0 - test_size)))
    train: List[int] = []
    test: List[int] = []
    for k in ordered:
        g = groups[k]
        if len(train) + len(g) <= n_train_target:
            train.extend(g)
        else:
            test.extend(g)
    ok = len(test) >= max(5, int(0.5 * test_size * n)) and len(train) >= 20
    if ok and y_class is not None:
        ok = len(set(y_class[test])) > 1 and len(set(y_class[train])) > 1 \
            and min(np.bincount(y_class[test].astype(int), minlength=2)) >= 2
    if ok:
        return np.array(sorted(train), dtype=int), np.array(sorted(test), dtype=int), "scaffold"
    idx = np.arange(n)
    strat = y_class if (y_class is not None and min(np.bincount(y_class.astype(int))) >= 2) else None
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    return np.sort(tr), np.sort(te), "random (scaffold split was not usable)"


def conformal_quantile(pipe: Any, X_train: np.ndarray, y_train: np.ndarray,
                       n_folds: int, seed: int, alpha: float = 0.10
                       ) -> Tuple[float, np.ndarray]:
    """Half-width of a (1 - alpha) prediction interval from cross-validated
    absolute residuals on the training set (cross-conformal). Also returns the
    out-of-fold training predictions."""
    cv = KFold(n_splits=min(n_folds, 5), shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oof = np.asarray(cross_val_predict(clone(pipe), X_train, y_train, cv=cv, n_jobs=1)).ravel()
    resid = np.abs(y_train - oof)
    n = len(resid)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(resid, level)), oof


def _ecfp4(mols: List[Any], nbits: int = 2048) -> np.ndarray:
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits)
    out = np.zeros((len(mols), nbits), dtype=np.float32)
    for i, m in enumerate(mols):
        if m is not None:
            out[i] = gen.GetFingerprintAsNumPy(m)
    return out


def _tanimoto_distance(Q: np.ndarray, T: np.ndarray) -> np.ndarray:
    inter = Q @ T.T
    union = Q.sum(axis=1)[:, None] + T.sum(axis=1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(union > 0, inter / union, 0.0)
    return 1.0 - sim


def fit_similarity_domain(train_mols: List[Any], k: int = 5) -> Dict[str, Any]:
    """Structure-based applicability domain. For each compound, the mean Tanimoto
    distance (ECFP4) to its k most similar training compounds is computed. A
    compound is IN the domain when this distance is not above the 95th
    percentile of the same quantity among the training compounds."""
    T = _ecfp4(train_mols)
    k = int(min(k, max(1, len(T) - 1)))
    D = _tanimoto_distance(T, T)
    np.fill_diagonal(D, np.inf)                           # ignore the compound itself
    train_d = np.sort(D, axis=1)[:, :k].mean(axis=1)
    return {"fps": T.astype(np.uint8), "k": k,
            "threshold": float(np.percentile(train_d, 95)),
            "train_mean": float(train_d.mean()), "train_d": train_d}


def similarity_distance(sim: Dict[str, Any], mols: List[Any]) -> np.ndarray:
    Q = _ecfp4(mols)
    D = _tanimoto_distance(Q, sim["fps"].astype(np.float32))
    return np.sort(D, axis=1)[:, :sim["k"]].mean(axis=1)


def fit_leverage_domain(pipe: Any, X_train: np.ndarray, max_components: int = 10) -> Dict[str, Any]:
    """Leverage (Williams-plot) applicability domain in the model's descriptor
    space. The preprocessed training matrix is reduced to its leading principal
    components; leverage h = x (X'X)^-1 x'. A compound is IN the domain when
    h <= h* = 3 (p + 1) / n, with p components and n training compounds."""
    from sklearn.decomposition import PCA
    Z = np.asarray(pipe[:-1].transform(X_train), dtype=float)
    n = Z.shape[0]
    p = int(max(1, min(max_components, Z.shape[1], n - 2)))
    pca = PCA(n_components=p, random_state=0).fit(Z)
    A = np.c_[np.ones(n), pca.transform(Z)]
    G = np.linalg.pinv(A.T @ A)
    h = np.einsum("ij,jk,ik->i", A, G, A)
    return {"pca": pca, "G": G, "p": p, "n": n, "h_star": float(3.0 * (p + 1) / n), "train_h": h}


def leverage(pipe: Any, lev: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = np.asarray(pipe[:-1].transform(X), dtype=float)
    A = np.c_[np.ones(Z.shape[0]), lev["pca"].transform(Z)]
    return np.einsum("ij,jk,ik->i", A, lev["G"], A)


def fit_domain(pipe: Any, X_train: np.ndarray, train_mols: List[Any], method: str) -> Dict[str, Any]:
    """Both applicability-domain definitions; `method` says which one decides
    the final IN / OUT call: 'similarity', 'leverage' or 'both' (IN only when
    inside both)."""
    return {"method": method, "similarity": fit_similarity_domain(train_mols),
            "leverage": fit_leverage_domain(pipe, X_train)}


def domain_flags(pipe: Any, ad: Dict[str, Any], mols: List[Any], X: np.ndarray,
                 train: bool = False) -> Dict[str, np.ndarray]:
    """Distances, leverages and IN / OUT flags for a set of compounds. With
    train=True the stored training values are used (leave-self-out distances)."""
    sim, lev = ad["similarity"], ad["leverage"]
    d = np.asarray(sim["train_d"]) if train else similarity_distance(sim, mols)
    h = np.asarray(lev["train_h"]) if train else leverage(pipe, lev, X)
    in_sim, in_lev = d <= sim["threshold"], h <= lev["h_star"]
    method = ad.get("method", "similarity")
    final = in_sim if method == "similarity" else in_lev if method == "leverage" else (in_sim & in_lev)
    return {"tanimoto_distance": d, "similarity": 1.0 - d, "in_similarity": in_sim,
            "leverage": h, "in_leverage": in_lev, "in_domain": final,
            "domain": np.where(final, "IN", "OUT")}


def slim_domain(ad: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of the domain object without the per-training-compound arrays that
    are only needed during training (keeps the saved model small)."""
    sim = {k: v for k, v in ad["similarity"].items() if k != "train_d"}
    lev = {k: v for k, v in ad["leverage"].items() if k != "train_h"}
    return {"method": ad["method"], "similarity": sim, "leverage": lev}


def y_randomization(pipe: Any, X_train: np.ndarray, y_train: np.ndarray, scoring: str,
                    cv: Any, n_perm: int, seed: int, real_train: float, real_cv: float,
                    classification: bool = False,
                    cancelled: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Y-randomization (Y-scrambling) test. The activities are shuffled, the same
    model is refitted in each cross-validation fold, and its fitted (training) and
    cross-validated scores are recorded. A real structure-activity relationship gives real scores far above
    every randomized one.

    Reported: the randomized scores, their mean and maximum, an empirical
    p-value, and for regression Roy's cRp2 = R * sqrt(R2 - mean(R2_random)),
    which should exceed 0.5."""
    from sklearn.model_selection import cross_validate
    rng = np.random.default_rng(seed)
    runs: List[Dict[str, float]] = []
    for i in range(int(n_perm)):
        if cancelled and cancelled():
            break
        yp = rng.permutation(y_train)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = cross_validate(clone(pipe), X_train, yp, cv=cv, scoring=scoring,
                                     n_jobs=1, return_train_score=True)
            tr = float(np.mean(res["train_score"]))       # fitted score of the randomized models
            cvs = float(np.mean(res["test_score"]))       # their cross-validated score
            corr = float(abs(np.corrcoef(y_train, yp)[0, 1])) if np.std(yp) > 0 else 0.0
            runs.append({"run": i + 1, "corr_with_original": corr, "train_score": tr,
                         "cv_score": cvs})
        except Exception:  # noqa: BLE001
            continue
    cv_scores = [r["cv_score"] for r in runs]
    tr_scores = [r["train_score"] for r in runs]
    out: Dict[str, Any] = {
        "runs": runs, "n": len(runs), "real_train": float(real_train), "real_cv": float(real_cv),
        "scrambled_scores": cv_scores,
        "scrambled_mean": float(np.mean(cv_scores)) if runs else float("nan"),
        "scrambled_max": float(np.max(cv_scores)) if runs else float("nan"),
        "scrambled_train_mean": float(np.mean(tr_scores)) if runs else float("nan"),
        "p_value": float((sum(1 for v in cv_scores if v >= real_cv) + 1) / (len(runs) + 1))
        if runs else float("nan"),
        "crp2": float("nan"),
    }
    if runs and not classification and real_train > 0:
        out["crp2"] = float(np.sqrt(real_train) * np.sqrt(max(real_train - out["scrambled_train_mean"], 0.0)))
    out["passed"] = bool(runs and out["scrambled_max"] < real_cv
                         and (classification or out["crp2"] > 0.5))
    return out
