"""Model zoo, leakage-free pipelines and optional Optuna tuning."""
from __future__ import annotations

import os
import warnings
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              StackingClassifier, StackingRegressor)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from .gpu import apply_device, run_with_fallback

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # noqa: BLE001
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:  # noqa: BLE001
    LGBMClassifier = LGBMRegressor = None

MAX_FEATURES = 500          # univariate filter size for wide (fingerprint) matrices
N_THREADS = max(1, (os.cpu_count() or 2) - 1)


def regressors(seed: int, use_gpu: bool) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "RandomForest": RandomForestRegressor(n_estimators=300, max_features=0.33, random_state=seed, n_jobs=N_THREADS),
        "GradientBoosting": GradientBoostingRegressor(random_state=seed),
        "HistGB": HistGradientBoostingRegressor(random_state=seed),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, max_features=0.33, random_state=seed, n_jobs=N_THREADS),
        "SVM": SVR(kernel="rbf", C=3.0),
        "KNN": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=800,
                            random_state=seed),
        "ElasticNet": ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000, random_state=seed),
        "PLS": PLSRegression(n_components=3),
        "Ridge": Ridge(alpha=10.0),
    }
    if XGBRegressor is not None:
        m["XGBoost"] = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                    n_jobs=N_THREADS, objective="reg:squarederror")
        apply_device(m["XGBoost"], "XGBoost", use_gpu)
    if LGBMRegressor is not None:
        m["LightGBM"] = LGBMRegressor(n_estimators=400, learning_rate=0.05, subsample=0.8,
                                      colsample_bytree=0.8, random_state=seed,
                                      n_jobs=N_THREADS, verbose=-1)
        apply_device(m["LightGBM"], "LightGBM", use_gpu)
    return m


def classifiers(seed: int, use_gpu: bool) -> Dict[str, Any]:
    m: Dict[str, Any] = {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=seed,
                                               n_jobs=N_THREADS, class_weight="balanced"),
        "GradientBoosting": GradientBoostingClassifier(random_state=seed),
        "HistGB": HistGradientBoostingClassifier(random_state=seed, class_weight="balanced"),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=seed,
                                           n_jobs=N_THREADS, class_weight="balanced"),
        "SVM": SVC(kernel="rbf", C=3.0, probability=True, class_weight="balanced",
                   random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=800,
                             random_state=seed),
        # 'Ridge' in the model list maps to L2-regularised logistic regression.
        "Ridge": LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"),
    }
    if XGBClassifier is not None:
        m["XGBoost"] = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8, random_state=seed,
                                     n_jobs=N_THREADS, eval_metric="logloss")
        apply_device(m["XGBoost"], "XGBoost", use_gpu)
    if LGBMClassifier is not None:
        m["LightGBM"] = LGBMClassifier(n_estimators=400, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.8, random_state=seed,
                                       n_jobs=N_THREADS, verbose=-1, class_weight="balanced")
        apply_device(m["LightGBM"], "LightGBM", use_gpu)
    return m


def preprocess_steps(n_features: int, classification: bool) -> List[Any]:
    """Imputation, constant-column removal, scaling and (for wide matrices) a
    univariate filter. All steps are fitted inside the pipeline, i.e. on the
    training fold only."""
    steps: List[Any] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=1e-4)),
        ("scaler", StandardScaler()),
    ]
    if n_features > MAX_FEATURES:
        steps.append(("select", SelectKBest(f_classif if classification else f_regression,
                                            k=MAX_FEATURES)))
    return steps


def make_pipeline(model: Any, n_features: int, classification: bool = False) -> Pipeline:
    return Pipeline(preprocess_steps(n_features, classification) + [("model", model)])


def make_stacking(base: Dict[str, Any], names: List[str], n_features: int,
                  classification: bool, seed: int) -> Pipeline:
    from sklearn.model_selection import KFold, StratifiedKFold
    estimators = [(n, clone(base[n])) for n in names]
    inner = (StratifiedKFold(3, shuffle=True, random_state=seed) if classification
             else KFold(3, shuffle=True, random_state=seed))
    if classification:
        stack = StackingClassifier(estimators=estimators,
                                   final_estimator=LogisticRegression(max_iter=5000),
                                   cv=inner, stack_method="predict_proba")
    else:
        stack = StackingRegressor(estimators=estimators, final_estimator=Ridge(alpha=1.0),
                                  cv=inner)
    return make_pipeline(stack, n_features, classification)


def cv_score(pipe: Pipeline, X: np.ndarray, y: np.ndarray, cv: Any, scoring: str,
             log: Optional[Callable[[str], None]] = None, label: str = "") -> np.ndarray:
    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return cross_val_score(clone(pipe), X, y, cv=cv, scoring=scoring, n_jobs=1,
                                   error_score="raise")
    return run_with_fallback(run, pipe, log, label)


def fit(pipe: Pipeline, X: np.ndarray, y: np.ndarray,
        log: Optional[Callable[[str], None]] = None, label: str = "") -> Pipeline:
    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pipe.fit(X, y)
    return run_with_fallback(run, pipe, log, label)


# --------------------------------------------------------------------------- #
# Optuna tuning (applied to the finalists only)
# --------------------------------------------------------------------------- #
def _space(name: str, trial: Any, classification: bool) -> Dict[str, Any]:
    if name in ("RandomForest", "ExtraTrees"):
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
                "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 24]),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5, 1.0])}
    if name == "XGBoost":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)}
    if name == "LightGBM":
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
                "num_leaves": trial.suggest_int("num_leaves", 8, 64),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
                "min_child_samples": trial.suggest_int("min_child_samples", 3, 30)}
    if name == "GradientBoosting":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0)}
    if name == "HistGB":
        return {"max_iter": trial.suggest_int("max_iter", 100, 600, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8]),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True)}
    if name == "SVM":
        return {"C": trial.suggest_float("C", 0.1, 100.0, log=True),
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto", 0.001, 0.01])}
    if name == "KNN":
        return {"n_neighbors": trial.suggest_int("n_neighbors", 2, 15),
                "weights": trial.suggest_categorical("weights", ["uniform", "distance"])}
    if name == "MLP":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 10.0, log=True),
                "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True)}
    if name == "Ridge":
        if classification:
            return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True)}
        return {"alpha": trial.suggest_float("alpha", 1e-2, 1e3, log=True)}
    if name == "ElasticNet":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95)}
    if name == "PLS":
        return {"n_components": trial.suggest_int("n_components", 2, 10)}
    return {}


def tune(name: str, base_model: Any, X: np.ndarray, y: np.ndarray, cv: Any, scoring: str,
         n_trials: int, seed: int, classification: bool,
         log: Optional[Callable[[str], None]] = None,
         cancelled: Optional[Callable[[], bool]] = None) -> Optional[Dict[str, Any]]:
    """Optuna search for one model. Returns {'params', 'score'} or None if skipped."""
    try:
        import optuna
    except Exception:  # noqa: BLE001
        if log:
            log("  Optuna is not installed - tuning skipped (pip install optuna).")
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        if cancelled and cancelled():
            raise optuna.TrialPruned()
        params = _space(name, trial, classification)
        if not params:
            raise optuna.TrialPruned()
        model = clone(base_model).set_params(**params)
        pipe = make_pipeline(model, X.shape[1], classification)
        try:
            return float(np.mean(cv_score(pipe, X, y, cv, scoring)))
        except Exception:  # noqa: BLE001
            raise optuna.TrialPruned()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)
    done = [t for t in study.trials if t.value is not None]
    if not done:
        return None
    return {"params": dict(study.best_params), "score": float(study.best_value)}
