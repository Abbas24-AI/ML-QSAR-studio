"""End-to-end ML-QSAR training pipeline.

data -> curation -> features -> scaffold split -> model grid (cross-validated on
the training set) -> optional tuning of the finalists -> stacking -> final test
evaluation -> trust checks (conformal intervals, applicability domain,
Y-scrambling) -> figures, tables and a deployable model bundle.

The best model is chosen by cross-validation on the TRAINING set. The held-out
test set is used once, to report the performance of the chosen model.
"""
from __future__ import annotations

import os
import platform
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold

from .. import __app_name__, __version__
from . import data as D
from . import features as F
from . import figures as G
from . import models as M
from . import validation as V
from .config import QSARConfig
from .gpu import detect_gpu, gpu_status_text, uses_gpu
from .io_utils import ensure_dir, save_json, save_model

Log = Optional[Callable[[str], None]]


class Cancelled(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
def _reg_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p = np.asarray(p, dtype=float).ravel()
    return {"r2": float(r2_score(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p))}


def _clf_metrics(y: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"roc_auc": float(roc_auc_score(y, prob)) if len(set(y)) > 1 else float("nan"),
            "pr_auc": float(average_precision_score(y, prob)) if len(set(y)) > 1 else float("nan"),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "mcc": float(matthews_corrcoef(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
            "confusion": cm.tolist()}


def _proba(pipe: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(pipe.predict_proba(X))[:, 1]


def _rank(results: Dict[str, Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    out = []
    for fs, mods in results.items():
        for name, r in mods.items():
            s = r.get("cv_mean")
            if s is not None and np.isfinite(s):
                out.append((fs, name, float(s)))
    return sorted(out, key=lambda t: t[2], reverse=True)


def _results_table(results: Dict[str, Dict[str, Any]], classification: bool) -> pd.DataFrame:
    rows = []
    for fs, mods in results.items():
        for name, r in mods.items():
            row = {"feature_set": fs, "model": name, "cv_mean": r.get("cv_mean"),
                   "cv_std": r.get("cv_std"), "tuned": bool(r.get("tuned", False)),
                   "device": r.get("device", "cpu"), "seconds": r.get("seconds"),
                   "error": r.get("error", "")}
            for part in ("train", "test"):
                for k, v in (r.get(part) or {}).items():
                    if k != "confusion":
                        row[f"{part}_{k}"] = v
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("cv_mean", ascending=False, na_position="last").reset_index(drop=True)
    return df


def _importance(pipe: Any, names: List[str]) -> Optional[Tuple[List[str], np.ndarray]]:
    model = pipe.named_steps["model"]
    vals = None
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float)).reshape(-1) \
            if np.ndim(model.coef_) == 1 or np.shape(model.coef_)[0] == 1 \
            else np.abs(np.asarray(model.coef_, dtype=float)).mean(axis=1)
    if vals is None:
        return None
    try:
        out_names = list(pipe[:-1].get_feature_names_out(np.asarray(names, dtype=object)))
    except Exception:  # noqa: BLE001
        return None
    if len(out_names) != len(vals):
        return None
    return out_names, vals


# --------------------------------------------------------------------------- #
def _grid(task: str, feature_sets: Dict[str, Tuple[np.ndarray, List[str]]], y: np.ndarray,
          tr: np.ndarray, te: np.ndarray, base: Dict[str, Any], enabled: List[str],
          cv: Any, scoring: str, say: Callable[[str], None],
          check: Callable[[], None], tick: Callable[[], None]) -> Dict[str, Dict[str, Any]]:
    """Cross-validate and fit every enabled model on every feature set."""
    clf = task == "classification"
    results: Dict[str, Dict[str, Any]] = {}
    for fs, (X, _names) in feature_sets.items():
        say(f"\n[{task}] Feature set {fs}  ({X.shape[1]} columns)")
        results[fs] = {}
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        for name in enabled:
            if name == "Stacking" or name not in base:
                continue
            check()
            t0 = time.time()
            pipe = M.make_pipeline(clone(base[name]), X.shape[1], clf)
            entry: Dict[str, Any] = {"device": "gpu" if uses_gpu(pipe) else "cpu"}
            try:
                scores = M.cv_score(pipe, Xtr, ytr, cv, scoring, say, name)
                M.fit(pipe, Xtr, ytr, say, name)
                entry["device"] = "gpu" if uses_gpu(pipe) else "cpu"
                entry["cv_mean"] = float(np.mean(scores))
                entry["cv_std"] = float(np.std(scores))
                if clf:
                    entry["train"] = _clf_metrics(ytr, _proba(pipe, Xtr))
                    entry["test"] = _clf_metrics(yte, _proba(pipe, Xte))
                    shown = f"CV AUC {entry['cv_mean']:.3f} | test AUC {entry['test']['roc_auc']:.3f}"
                else:
                    entry["train"] = _reg_metrics(ytr, pipe.predict(Xtr))
                    entry["test"] = _reg_metrics(yte, pipe.predict(Xte))
                    shown = f"CV R2 {entry['cv_mean']:.3f} | test R2 {entry['test']['r2']:.3f}"
                entry["seconds"] = round(time.time() - t0, 1)
                say(f"  {name:<17} {shown}  ({entry['seconds']} s, {entry['device']})")
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                say(f"  {name:<17} skipped - {entry['error'][:120]}")
            results[fs][name] = entry
            tick()
    return results


def _finalise(task: str, results: Dict[str, Dict[str, Any]],
              feature_sets: Dict[str, Tuple[np.ndarray, List[str]]], y: np.ndarray,
              tr: np.ndarray, te: np.ndarray, base: Dict[str, Any], enabled: List[str],
              cv: Any, scoring: str, cfg: QSARConfig, say: Callable[[str], None],
              check: Callable[[], None]) -> Dict[str, Any]:
    """Tune the finalists, build the stacking ensemble, pick the winner by CV."""
    clf = task == "classification"
    ranked = _rank(results)
    if not ranked:
        raise RuntimeError(f"No {task} model could be trained. See the log for the errors.")
    tuned_models: Dict[Tuple[str, str], Any] = {}

    if cfg.n_trials > 0:
        say(f"\n[{task}] Optuna tuning of the top 3 candidates ({cfg.n_trials} trials each)")
        for fs, name, score in ranked[:3]:
            check()
            X = feature_sets[fs][0]
            res = M.tune(name, base[name], X[tr], y[tr], cv, scoring, cfg.n_trials, cfg.seed,
                         clf, say, None)
            if not res:
                continue
            if res["score"] > score + 1e-6:
                model = clone(base[name]).set_params(**res["params"])
                pipe = M.make_pipeline(model, X.shape[1], clf)
                M.fit(pipe, X[tr], y[tr], say, name)
                e = results[fs][name]
                e.update({"cv_mean": res["score"], "cv_std": float("nan"), "tuned": True,
                          "tuned_params": res["params"]})
                if clf:
                    e["train"] = _clf_metrics(y[tr], _proba(pipe, X[tr]))
                    e["test"] = _clf_metrics(y[te], _proba(pipe, X[te]))
                else:
                    e["train"] = _reg_metrics(y[tr], pipe.predict(X[tr]))
                    e["test"] = _reg_metrics(y[te], pipe.predict(X[te]))
                tuned_models[(fs, name)] = model
                say(f"  {name} on {fs}: CV {score:.3f} -> {res['score']:.3f} (kept)")
            else:
                say(f"  {name} on {fs}: no improvement over defaults ({score:.3f})")
        ranked = _rank(results)

    best_fs = ranked[0][0]
    if "Stacking" in enabled:
        check()
        on_fs = [(n, s) for f, n, s in ranked if f == best_fs][:3]
        if len(on_fs) >= 2:
            names = [n for n, _ in on_fs]
            say(f"\n[{task}] Stacking on {best_fs}: {', '.join(names)}")
            X = feature_sets[best_fs][0]
            members = {n: tuned_models.get((best_fs, n), base[n]) for n in names}
            t0 = time.time()
            entry: Dict[str, Any] = {"members": names}
            try:
                pipe = M.make_stacking(members, names, X.shape[1], clf, cfg.seed)
                scores = M.cv_score(pipe, X[tr], y[tr], cv, scoring, say, "Stacking")
                M.fit(pipe, X[tr], y[tr], say, "Stacking")
                entry.update({"cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores)),
                              "device": "gpu" if uses_gpu(pipe) else "cpu"})
                if clf:
                    entry["train"] = _clf_metrics(y[tr], _proba(pipe, X[tr]))
                    entry["test"] = _clf_metrics(y[te], _proba(pipe, X[te]))
                else:
                    entry["train"] = _reg_metrics(y[tr], pipe.predict(X[tr]))
                    entry["test"] = _reg_metrics(y[te], pipe.predict(X[te]))
                entry["seconds"] = round(time.time() - t0, 1)
                say(f"  Stacking          CV {entry['cv_mean']:.3f}  ({entry['seconds']} s)")
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                entry["error"] = f"{type(exc).__name__}: {exc}"
                say(f"  Stacking skipped - {entry['error'][:120]}")
            results[best_fs]["Stacking"] = entry
            ranked = _rank(results)

    fs, name, score = ranked[0]
    X, names = feature_sets[fs]
    if name == "Stacking":
        members = results[fs]["Stacking"]["members"]
        pipe = M.make_stacking({n: tuned_models.get((fs, n), base[n]) for n in members},
                               members, X.shape[1], clf, cfg.seed)
    else:
        pipe = M.make_pipeline(clone(tuned_models.get((fs, name), base[name])), X.shape[1], clf)
    M.fit(pipe, X[tr], y[tr], say, name)
    say(f"\n[{task}] Selected by cross-validation: {name} on {fs} (CV {score:.3f})")
    return {"feature_set": fs, "model": name, "cv_mean": score,
            "cv_std": results[fs][name].get("cv_std"), "pipeline": pipe,
            "X": X, "names": names, "tuned": bool(results[fs][name].get("tuned", False)),
            "tuned_params": results[fs][name].get("tuned_params")}


# --------------------------------------------------------------------------- #
def train_full(config: Any, log_cb: Log = None,
               progress_cb: Optional[Callable[[int, str], None]] = None,
               cancel_cb: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    cfg = config if isinstance(config, QSARConfig) else QSARConfig(**{
        k: v for k, v in dict(config).items() if k in QSARConfig.__dataclass_fields__})
    cfg.validate()
    out_dir = cfg.output_dir
    fig_dir = os.path.join(out_dir, "figures")
    ensure_dir(out_dir)
    ensure_dir(fig_dir)
    log_lines: List[str] = []
    t_start = time.time()

    def say(msg: str) -> None:
        log_lines.append(str(msg))
        if log_cb:
            try:
                log_cb(str(msg))
            except Exception:  # noqa: BLE001
                pass
        else:
            print(msg, flush=True)

    def progress(pct: int, text: str) -> None:
        if progress_cb:
            try:
                progress_cb(int(pct), text)
            except Exception:  # noqa: BLE001
                pass

    def cancelled() -> bool:
        return bool(cancel_cb and cancel_cb())

    def check() -> None:
        if cancelled():
            raise Cancelled("Cancelled by user.")

    warnings.filterwarnings("ignore")
    np.random.seed(cfg.seed)
    p_label = "p" + cfg.standard_type
    figures: List[str] = []
    say(f"{__app_name__} v{__version__} - Sunway University")
    say(gpu_status_text() if cfg.use_gpu else "GPU: switched off by the user; using CPU.")

    # ---- 1. data -------------------------------------------------------- #
    progress(2, "Loading data")
    say("\n[1/6] Data")
    if cfg.data_source == "chembl":
        say(f"  Source: ChEMBL target {cfg.target_chembl_id}, {cfg.standard_type}")
        raw = D.fetch_chembl(cfg.target_chembl_id, cfg.standard_type, say, cancelled)
    else:
        say(f"  Source: file {cfg.input_file} (values in {cfg.standard_units})")
        raw, kind = D.load_user_file(cfg.input_file, cfg.standard_units)
        say(f"  File content: {'activity values' if kind == 'value' else 'active / inactive labels only'}")
    raw.to_csv(os.path.join(out_dir, "raw_data.csv"), index=False)
    cur, summary = D.curate(raw, cfg.active_nM, cfg.inactive_nM, say)
    cur.to_csv(os.path.join(out_dir, "curated_data.csv"), index=False)
    check()

    smiles = cur["smiles"].tolist()
    mols = D.mols_from_smiles(smiles)
    p_all = cur["pActivity"].values.astype(float)
    has_p = np.isfinite(p_all)
    cls = cur["activity_class"].values
    do_reg = cfg.task in ("regression", "both") and has_p.sum() >= 30
    is_lab = np.isin(cls, ["active", "inactive"])
    n_act, n_inact = int((cls == "active").sum()), int((cls == "inactive").sum())
    do_clf = cfg.task in ("classification", "both") and min(n_act, n_inact) >= 10
    if cfg.task in ("regression", "both") and not do_reg:
        say("  Regression skipped: fewer than 30 compounds have a numeric activity value.")
    if cfg.task in ("classification", "both") and not do_clf:
        say(f"  Classification skipped: it needs at least 10 active and 10 inactive compounds "
            f"(found {n_act} active, {n_inact} inactive). Adjust the thresholds to change this.")
    if not (do_reg or do_clf):
        raise RuntimeError("Not enough data to train a model. At least 30 compounds with "
                           "activity values (regression) or 10 per class (classification) "
                           "are needed.")
    if has_p.any():
        figures.append(G.activity_distribution(
            p_all[has_p], summary["active_threshold_p"], summary["inactive_threshold_p"],
            {"active": n_act, "inactive": n_inact,
             "intermediate": summary["n_intermediate"]}, p_label, fig_dir))

    # ---- 2. features ---------------------------------------------------- #
    progress(8, "Computing features")
    say("\n[2/6] Features")
    recipe = F.make_recipe(cfg.desc_1d, cfg.desc_2d, cfg.desc_3d, cfg.fp_types, cfg.pharm,
                           cfg.fp_nbits, cfg.seed)
    blocks = F.build_blocks(mols, recipe, log=say, cancelled=cancelled)
    check()
    if not blocks:
        raise RuntimeError("No features were produced. Enable at least one feature category.")
    for key, (Xb, nb) in blocks.items():
        say(f"  {F.BLOCK_LABELS[key]}: {Xb.shape[1]} columns")
    offered = F.candidate_feature_sets(list(blocks))
    wanted = [fs for fs in cfg.feature_sets if fs in offered] if cfg.feature_sets else []
    fs_names = wanted or F.default_feature_sets(list(blocks))
    skipped = [fs for fs in (cfg.feature_sets or []) if fs not in offered]
    if skipped:
        say("  Feature sets not available with the chosen categories (skipped): " + ", ".join(skipped))
    all_sets = {fs: F.assemble(blocks, fs) for fs in fs_names}
    feat_dir = os.path.join(out_dir, "features")
    ensure_dir(feat_dir)
    for key, (Xb, nb) in blocks.items():
        if key == "FP":
            np.save(os.path.join(feat_dir, "fingerprints.npy"), Xb.astype(np.float32))
            with open(os.path.join(feat_dir, "fingerprint_columns.txt"), "w") as fh:
                fh.write("\n".join(nb) + "\n")
        else:
            df_b = pd.DataFrame(Xb, columns=nb)
            df_b.insert(0, "smiles", smiles)
            df_b.to_csv(os.path.join(feat_dir, f"{key}_{'pharmacophore' if key == 'PH' else 'descriptors'}.csv"),
                        index=False)
    say("  Feature sets: " + ", ".join(f"{fs} ({all_sets[fs][0].shape[1]})" for fs in fs_names))

    enabled = list(cfg.enabled_models)
    n_units = 0
    if do_reg:
        n_units += len(fs_names) * len([m for m in enabled if m != "Stacking"])
    if do_clf:
        n_units += len(fs_names) * len([m for m in enabled if m not in ("Stacking", "ElasticNet", "PLS")])
    done = [0]

    def tick() -> None:
        done[0] += 1
        progress(12 + int(68 * done[0] / max(1, n_units)), f"Training models ({done[0]}/{n_units})")

    bundle: Dict[str, Any] = {
        "app": __app_name__, "app_version": __version__, "p_label": p_label,
        "standard_type": cfg.standard_type, "recipe": recipe,
        "thresholds": {"active_nM": cfg.active_nM, "inactive_nM": cfg.inactive_nM,
                       "active_p": summary["active_threshold_p"],
                       "inactive_p": summary["inactive_threshold_p"]},
        "regression": None, "classification": None,
    }
    report: Dict[str, Any] = {"data": summary, "config": cfg.to_dict(),
                              "gpu": detect_gpu(), "platform": platform.platform()}

    # ---- 3. regression -------------------------------------------------- #
    if do_reg:
        say("\n[3/6] Regression models")
        idx = np.where(has_p)[0]
        sm = [smiles[i] for i in idx]
        y = p_all[idx]
        tr, te, how = V.scaffold_split(sm, cfg.test_size, cfg.seed)
        say(f"  Split: {how}; training {len(tr)}, test {len(te)}")
        sets = {fs: (X[idx], names) for fs, (X, names) in all_sets.items()}
        cv = KFold(n_splits=int(min(cfg.n_folds, 10)), shuffle=True, random_state=cfg.seed)
        base = M.regressors(cfg.seed, cfg.use_gpu)
        res = _grid("regression", sets, y, tr, te, base, enabled, cv, "r2", say, check, tick)
        best = _finalise("regression", res, sets, y, tr, te, base, enabled, cv, "r2", cfg, say, check)
        progress(82, "Validating the regression model")
        pipe, X = best["pipeline"], best["X"]
        p_tr = np.asarray(pipe.predict(X[tr])).ravel()
        p_te = np.asarray(pipe.predict(X[te])).ravel()
        m_tr, m_te = _reg_metrics(y[tr], p_tr), _reg_metrics(y[te], p_te)
        say(f"  Test set: R2 {m_te['r2']:.3f}, RMSE {m_te['rmse']:.3f}, MAE {m_te['mae']:.3f}")

        check()
        q, oof = V.conformal_quantile(pipe, X[tr], y[tr], cfg.n_folds, cfg.seed)
        coverage = float(np.mean(np.abs(y[te] - p_te) <= q))
        say(f"  90% prediction interval: +/- {q:.2f} log units; test coverage {coverage:.0%}")

        # applicability domain: IN / OUT for every training and test compound
        sub_mols = [mols[i] for i in idx]
        tr_mols, te_mols = [sub_mols[i] for i in tr], [sub_mols[i] for i in te]
        ad = V.fit_domain(pipe, X[tr], tr_mols, cfg.ad_method)
        f_tr = V.domain_flags(pipe, ad, tr_mols, X[tr], train=True)
        f_te = V.domain_flags(pipe, ad, te_mols, X[te])
        in_dom = f_te["in_domain"]
        sd = float(np.std(y[tr] - oof)) or 1.0                    # SD of cross-validated residuals
        z_tr, z_te = (y[tr] - oof) / sd, (y[te] - p_te) / sd
        n_in, n_out = int(in_dom.sum()), int((~in_dom).sum())
        rmse_in = float(np.sqrt(np.mean((y[te] - p_te)[in_dom] ** 2))) if n_in else float("nan")
        rmse_out = float(np.sqrt(np.mean((y[te] - p_te)[~in_dom] ** 2))) if n_out else float("nan")
        r2_in = float(r2_score(y[te][in_dom], p_te[in_dom])) if n_in > 2 else float("nan")
        say(f"  Applicability domain ({cfg.ad_method}): test set {n_in} IN, {n_out} OUT; "
            f"RMSE in-domain {rmse_in:.3f}, out-of-domain {rmse_out:.3f}")
        check()

        # Y-randomization
        scr = V.y_randomization(pipe, X[tr], y[tr], "r2",
                                KFold(3, shuffle=True, random_state=cfg.seed), cfg.n_scramble,
                                cfg.seed, m_tr["r2"], best["cv_mean"], False, cancelled)
        if scr["runs"]:
            say(f"  Y-randomization ({scr['n']} runs): real CV R2 {best['cv_mean']:.3f}; randomized "
                f"mean {scr['scrambled_mean']:.3f}, max {scr['scrambled_max']:.3f}; "
                f"cRp2 {scr['crp2']:.3f}; p = {scr['p_value']:.3f} -> "
                f"{'PASSED' if scr['passed'] else 'NOT PASSED'}")
            pd.DataFrame(scr["runs"]).rename(columns={"train_score": "train_r2", "cv_score": "cv_r2"}
                                             ).to_csv(os.path.join(out_dir, "y_randomization.csv"), index=False)

        cv_tab = {m: {fs: res[fs].get(m, {}).get("cv_mean", np.nan) for fs in fs_names}
                  for m in enabled}
        te_tab = {m: {fs: (res[fs].get(m, {}).get("test") or {}).get("r2", np.nan)
                      for fs in fs_names} for m in enabled}
        figures.append(G.heatmap(cv_tab, enabled, fs_names,
                                 "Regression: cross-validated R$^2$ (training set)",
                                 "CV R$^2$", fig_dir, "02_regression_model_comparison_cv.png"))
        figures.append(G.heatmap(te_tab, enabled, fs_names, "Regression: test-set R$^2$",
                                 "Test R$^2$", fig_dir, "02b_regression_model_comparison_test.png"))
        title = f"{best['model']} on {best['feature_set']}"
        figures.append(G.observed_vs_predicted(y[tr], p_tr, y[te], p_te, m_te["r2"], m_te["rmse"],
                                               title, p_label, fig_dir, q))
        figures.append(G.residuals(y[te], p_te, p_label, fig_dir))
        if scr["runs"]:
            figures.append(G.y_randomization(scr, "R$^2$", fig_dir, "05_y_randomization.png"))
        figures.append(G.applicability_domain(f_tr, f_te, np.abs(y[te] - p_te), ad, fig_dir))
        figures.append(G.williams_plot(f_tr["leverage"], z_tr, f_te["leverage"], z_te,
                                       ad["leverage"]["h_star"], fig_dir))
        figures.append(G.prediction_intervals(y[te], p_te, q, coverage, p_label, fig_dir))
        imp = _importance(pipe, best["names"])
        if imp:
            figures.append(G.feature_importance(imp[0], imp[1], f"Top features - {title}", fig_dir))

        _results_table(res, False).to_csv(os.path.join(out_dir, "results_regression.csv"), index=False)
        pd.DataFrame({
            "compound_id": cur["compound_id"].values[idx][te], "domain": f_te["domain"],
            f"observed_{p_label}": y[te], f"predicted_{p_label}": p_te,
            "PI90_low": p_te - q, "PI90_high": p_te + q, "smiles": np.array(sm)[te],
        }).to_csv(os.path.join(out_dir, "test_set_predictions.csv"), index=False)
        ad_rows = []
        for name, ii, fl, obs, pred, zz in (("training", tr, f_tr, y[tr], oof, z_tr),
                                            ("test", te, f_te, y[te], p_te, z_te)):
            ad_rows.append(pd.DataFrame({
                "set": name, "compound_id": cur["compound_id"].values[idx][ii],
                "domain": fl["domain"], "smiles": np.array(sm)[ii], f"observed_{p_label}": obs,
                f"predicted_{p_label}": pred, "residual": obs - pred, "std_residual": zz,
                "similarity_to_training": fl["similarity"], "in_domain_similarity": fl["in_similarity"],
                "leverage": fl["leverage"], "in_domain_leverage": fl["in_leverage"],
                "response_outlier": np.abs(zz) > 3.0}))
        pd.concat(ad_rows).to_csv(os.path.join(out_dir, "applicability_domain.csv"), index=False)
        reg_meta = {"feature_set": best["feature_set"], "model": best["model"],
                    "cv_r2_mean": best["cv_mean"], "cv_r2_std": best["cv_std"],
                    "tuned": best["tuned"], "tuned_params": best["tuned_params"],
                    "split": how, "n_train": int(len(tr)), "n_test": int(len(te)),
                    "train": m_tr, "test": m_te, "conformal_q90": q, "coverage_90pi": coverage,
                    "pi_width": 2 * q,
                    "ad": {"method": cfg.ad_method,
                           "similarity_threshold": 1.0 - ad["similarity"]["threshold"],
                           "leverage_threshold": ad["leverage"]["h_star"],
                           "n_test_in": n_in, "n_test_out": n_out,
                           "n_train_out": int((~f_tr["in_domain"]).sum()),
                           "test_rmse_in": rmse_in, "test_rmse_out": rmse_out, "test_r2_in": r2_in},
                    "ad_test_inside_fraction": float(np.mean(in_dom)),
                    "y_scrambling": {k: v for k, v in scr.items() if k != "runs"}}
        bundle["regression"] = {"pipeline": pipe, "feature_set": best["feature_set"],
                                "model": best["model"], "conformal_q90": q,
                                "ad": V.slim_domain(ad), "metrics": reg_meta}
        report["regression"] = {"best": reg_meta, "all_models": res}

    # ---- 4. classification ---------------------------------------------- #
    if do_clf:
        say("\n[4/6] Classification models (active vs inactive)")
        idx = np.where(is_lab)[0]
        sm = [smiles[i] for i in idx]
        y = (cls[idx] == "active").astype(int)
        tr, te, how = V.scaffold_split(sm, cfg.test_size, cfg.seed, y_class=y)
        say(f"  Split: {how}; training {len(tr)} ({int(y[tr].sum())} active), "
            f"test {len(te)} ({int(y[te].sum())} active)")
        sets = {fs: (X[idx], names) for fs, (X, names) in all_sets.items()}
        n_splits = int(max(2, min(cfg.n_folds, np.bincount(y[tr], minlength=2).min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.seed)
        base = M.classifiers(cfg.seed, cfg.use_gpu)
        res = _grid("classification", sets, y, tr, te, base, enabled, cv, "roc_auc", say, check, tick)
        best = _finalise("classification", res, sets, y, tr, te, base, enabled, cv, "roc_auc",
                         cfg, say, check)
        progress(92, "Validating the classification model")
        pipe, X = best["pipeline"], best["X"]
        prob_te = _proba(pipe, X[te])
        m_tr, m_te = _clf_metrics(y[tr], _proba(pipe, X[tr])), _clf_metrics(y[te], prob_te)
        say(f"  Test set: ROC-AUC {m_te['roc_auc']:.3f}, PR-AUC {m_te['pr_auc']:.3f}, "
            f"balanced accuracy {m_te['balanced_accuracy']:.3f}, MCC {m_te['mcc']:.3f}")
        check()
        scr = V.y_randomization(pipe, X[tr], y[tr], "roc_auc",
                                StratifiedKFold(min(3, n_splits), shuffle=True, random_state=cfg.seed),
                                cfg.n_scramble, cfg.seed, m_tr["roc_auc"], best["cv_mean"], True,
                                cancelled)
        if scr["runs"]:
            say(f"  Y-randomization ({scr['n']} runs): real CV AUC {best['cv_mean']:.3f}; randomized "
                f"mean {scr['scrambled_mean']:.3f}, max {scr['scrambled_max']:.3f}; "
                f"p = {scr['p_value']:.3f} -> {'PASSED' if scr['passed'] else 'NOT PASSED'}")
            pd.DataFrame(scr["runs"]).rename(columns={"train_score": "train_auc", "cv_score": "cv_auc"}
                                             ).to_csv(os.path.join(out_dir, "y_randomization_classification.csv"),
                                                      index=False)
        sub_mols = [mols[i] for i in idx]
        tr_mols, te_mols = [sub_mols[i] for i in tr], [sub_mols[i] for i in te]
        ad = V.fit_domain(pipe, X[tr], tr_mols, cfg.ad_method)
        f_te = V.domain_flags(pipe, ad, te_mols, X[te])
        say(f"  Applicability domain ({cfg.ad_method}): test set {int(f_te['in_domain'].sum())} IN, "
            f"{int((~f_te['in_domain']).sum())} OUT")

        clf_models = [m for m in enabled if m not in ("ElasticNet", "PLS")]
        cv_tab = {m: {fs: res[fs].get(m, {}).get("cv_mean", np.nan) for fs in fs_names}
                  for m in clf_models}
        figures.append(G.heatmap(cv_tab, clf_models, fs_names,
                                 "Classification: cross-validated ROC-AUC (training set)",
                                 "CV ROC-AUC", fig_dir, "09_classification_model_comparison_cv.png"))
        title = f"{best['model']} on {best['feature_set']}"
        figures.append(G.roc_pr(y[te], prob_te, m_te["roc_auc"], m_te["pr_auc"], title, fig_dir))
        figures.append(G.confusion(np.array(m_te["confusion"]), f"Test set - {title}", fig_dir))
        if scr["runs"]:
            figures.append(G.y_randomization(scr, "ROC-AUC", fig_dir,
                                             "12_classification_y_randomization.png"))
        imp = _importance(pipe, best["names"])
        if imp:
            figures.append(G.feature_importance(imp[0], imp[1], f"Top features - {title}", fig_dir,
                                                "13_classification_feature_importance.png"))
        _results_table(res, True).to_csv(os.path.join(out_dir, "results_classification.csv"), index=False)
        pd.DataFrame({
            "compound_id": cur["compound_id"].values[idx][te], "smiles": np.array(sm)[te],
            "observed_class": np.where(y[te] == 1, "active", "inactive"),
            "prob_active": prob_te,
            "predicted_class": np.where(prob_te >= 0.5, "active", "inactive"),
            "similarity_to_training": f_te["similarity"], "leverage": f_te["leverage"],
            "domain": f_te["domain"],
        }).to_csv(os.path.join(out_dir, "test_set_class_predictions.csv"), index=False)
        clf_meta = {"feature_set": best["feature_set"], "model": best["model"],
                    "cv_auc_mean": best["cv_mean"], "cv_auc_std": best["cv_std"],
                    "tuned": best["tuned"], "tuned_params": best["tuned_params"],
                    "split": how, "n_train": int(len(tr)), "n_test": int(len(te)),
                    "n_train_active": int(y[tr].sum()), "n_test_active": int(y[te].sum()),
                    "train": m_tr, "test": m_te,
                    "ad": {"method": cfg.ad_method, "n_test_in": int(f_te["in_domain"].sum()),
                           "n_test_out": int((~f_te["in_domain"]).sum())},
                    "y_scrambling": {k: v for k, v in scr.items() if k != "runs"}}
        bundle["classification"] = {"pipeline": pipe, "feature_set": best["feature_set"],
                                    "model": best["model"], "ad": V.slim_domain(ad),
                                    "metrics": clf_meta}
        report["classification"] = {"best": clf_meta, "all_models": res}

    # ---- 5. save -------------------------------------------------------- #
    progress(96, "Saving the model and reports")
    say("\n[5/6] Saving")
    save_model(os.path.join(out_dir, "best_model.pkl"), bundle)
    meta = {k: v for k, v in bundle.items() if k not in ("regression", "classification")}
    for part in ("regression", "classification"):
        meta[part] = (bundle[part] or {}).get("metrics") if bundle[part] else None
    meta["platform"] = platform.platform()
    meta["figures"] = [os.path.basename(f) for f in figures]
    save_json(os.path.join(out_dir, "best_model_meta.json"), meta)
    report["figures"] = meta["figures"]
    report["seconds"] = round(time.time() - t_start, 1)
    save_json(os.path.join(out_dir, "enhanced_results.json"), report)
    say(f"  Model bundle: best_model.pkl; {len(figures)} figures in the 'figures' folder")
    say(f"\n[6/6] Finished in {report['seconds'] / 60:.1f} min. Output: {out_dir}")
    with open(os.path.join(out_dir, "run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log_lines) + "\n")
    progress(100, "Finished")
    return {"status": "ok", "output_dir": out_dir, "figures": figures, "meta": meta,
            "summary": summary}
