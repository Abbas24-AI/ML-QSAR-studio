"""Publication-style figures (300 dpi PNG). Uses Matplotlib's object API with
the Agg canvas so it is safe to call from the training thread."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional  # noqa: F401

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BLUE, ORANGE, GREEN, RED, GREY = "#07538a", "#e08a00", "#2e8b57", "#c0392b", "#7f8c8d"
DPI = 300


def _new(w: float = 6.4, h: float = 4.8, nrows: int = 1, ncols: int = 1):
    fig = Figure(figsize=(w, h), dpi=DPI)
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols)
    return fig, axes


def _save(fig: Figure, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white")
    return path


def _style(ax, xlabel: str, ylabel: str, title: str = "") -> None:
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def activity_distribution(p: np.ndarray, p_active: float, p_inactive: float,
                          counts: Dict[str, int], p_label: str, out_dir: str) -> str:
    fig, ax = _new(6.8, 4.4)
    ax.hist(p, bins=30, color=BLUE, alpha=0.85, edgecolor="white")
    ax.axvline(p_active, color=GREEN, lw=1.8, ls="--",
               label=f"Active >= {p_active:.2f}  (n = {counts.get('active', 0)})")
    ax.axvline(p_inactive, color=RED, lw=1.8, ls="--",
               label=f"Inactive <= {p_inactive:.2f}  (n = {counts.get('inactive', 0)})")
    if p_active > p_inactive:
        ax.axvspan(p_inactive, p_active, color=GREY, alpha=0.15,
                   label=f"Intermediate (n = {counts.get('intermediate', 0)})")
    _style(ax, p_label, "Number of compounds", "Activity distribution and class thresholds")
    ax.legend(fontsize=8, frameon=False)
    return _save(fig, out_dir, "01_activity_distribution.png")


def heatmap(table: Dict[str, Dict[str, float]], row_order: List[str], col_order: List[str],
            title: str, cbar_label: str, out_dir: str, name: str) -> str:
    rows = [r for r in row_order if r in table]
    M = np.array([[table[r].get(c, np.nan) for c in col_order] for r in rows], dtype=float)
    fig, ax = _new(1.3 + 1.05 * len(col_order), 1.2 + 0.42 * len(rows))
    finite = M[np.isfinite(M)]
    vmin = float(max(min(finite.min(), 0.0), -0.2)) if finite.size else 0.0
    vmax = float(max(finite.max(), 0.5)) if finite.size else 1.0
    im = ax.imshow(np.clip(M, vmin, vmax), cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels(col_order, fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    mid = (vmin + vmax) / 2
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > mid else "black")
            else:
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color=GREY)
    ax.set_title(title, fontsize=11, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return _save(fig, out_dir, name)


def observed_vs_predicted(y_tr, p_tr, y_te, p_te, r2_te: float, rmse_te: float,
                          title: str, p_label: str, out_dir: str,
                          q: Optional[float] = None) -> str:
    fig, ax = _new(5.4, 5.2)
    lo = float(min(np.min(y_tr), np.min(y_te), np.min(p_tr), np.min(p_te))) - 0.3
    hi = float(max(np.max(y_tr), np.max(y_te), np.max(p_tr), np.max(p_te))) + 0.3
    ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--")
    if q is not None and np.isfinite(q):
        ax.fill_between([lo, hi], [lo - q, hi - q], [lo + q, hi + q], color=GREY, alpha=0.15,
                        label=f"90% prediction interval (+/- {q:.2f})")
    ax.scatter(y_tr, p_tr, s=12, color=GREY, alpha=0.45, label=f"Training (n = {len(y_tr)})")
    ax.scatter(y_te, p_te, s=22, color=BLUE, alpha=0.9, edgecolor="white", lw=0.4,
               label=f"Test (n = {len(y_te)})")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    _style(ax, f"Observed {p_label}", f"Predicted {p_label}", title)
    ax.text(0.97, 0.05, f"Test R$^2$ = {r2_te:.3f}\nTest RMSE = {rmse_te:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec=GREY, lw=0.6))
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    return _save(fig, out_dir, "03_observed_vs_predicted.png")


def residuals(y_te, p_te, p_label: str, out_dir: str) -> str:
    res = np.asarray(y_te) - np.asarray(p_te)
    fig, (a1, a2) = _new(9.0, 4.0, 1, 2)
    a1.scatter(p_te, res, s=20, color=BLUE, alpha=0.85, edgecolor="white", lw=0.4)
    a1.axhline(0, color="black", lw=1, ls="--")
    _style(a1, f"Predicted {p_label}", "Residual (observed - predicted)", "Test-set residuals")
    a2.hist(res, bins=20, color=BLUE, alpha=0.85, edgecolor="white")
    a2.axvline(0, color="black", lw=1, ls="--")
    _style(a2, "Residual", "Number of compounds",
           f"Residual distribution (mean {res.mean():+.2f}, SD {res.std():.2f})")
    return _save(fig, out_dir, "04_residuals.png")


def y_randomization(scr: Dict[str, Any], metric: str, out_dir: str, name: str) -> str:
    """Left: fitted and cross-validated score of each randomized model against
    its correlation with the original activities. Right: distribution of the
    randomized cross-validated scores against the real model."""
    runs = scr["runs"]
    corr = [r["corr_with_original"] for r in runs]
    tr = [r["train_score"] for r in runs]
    cvs = [r["cv_score"] for r in runs]
    fig, (a1, a2) = _new(9.6, 4.2, 1, 2)
    a1.scatter(corr, tr, s=26, color=ORANGE, alpha=0.85, label="Randomized, fitted")
    a1.scatter(corr, cvs, s=26, color=GREY, alpha=0.85, marker="s", label="Randomized, cross-validated")
    a1.scatter([1.0], [scr["real_train"]], s=90, color=BLUE, marker="*", label="Real model, fitted")
    a1.scatter([1.0], [scr["real_cv"]], s=60, color=GREEN, marker="D", label="Real model, cross-validated")
    a1.set_xlim(-0.03, 1.06)
    _style(a1, "|Correlation| between randomized and original activities", metric,
           "Y-randomization test")
    a1.legend(fontsize=7, frameon=True, framealpha=0.9, loc="center")
    a2.hist(cvs, bins=max(5, min(15, len(cvs))), color=ORANGE, alpha=0.85, edgecolor="white",
            label=f"Randomized (n = {len(cvs)})")
    a2.axvline(scr["real_cv"], color=BLUE, lw=2.2, label=f"Real model ({scr['real_cv']:.3f})")
    extra = f"p = {scr['p_value']:.3f}"
    if np.isfinite(scr.get("crp2", np.nan)):
        extra = f"cR$_p^2$ = {scr['crp2']:.3f}, " + extra
    _style(a2, f"Cross-validated {metric}", "Number of runs",
           f"{'PASSED' if scr.get('passed') else 'NOT PASSED'}: {extra}")
    a2.legend(fontsize=8, frameon=False)
    return _save(fig, out_dir, name)


def applicability_domain(f_tr: Dict[str, Any], f_te: Dict[str, Any], abs_err_test,
                         ad: Dict[str, Any], out_dir: str) -> str:
    """Similarity-based domain: distance distributions and error against distance.
    Points are coloured by the final IN / OUT call."""
    d_train, d_test = np.asarray(f_tr["tanimoto_distance"]), np.asarray(f_te["tanimoto_distance"])
    threshold = ad["similarity"]["threshold"]
    fig, (a1, a2) = _new(9.2, 4.0, 1, 2)
    bins = np.linspace(0, float(max(np.max(d_train), np.max(d_test))) * 1.02, 30)
    a1.hist(d_train, bins=bins, color=GREY, alpha=0.7, label="Training")
    a1.hist(d_test, bins=bins, color=BLUE, alpha=0.8, label="Test")
    a1.axvline(threshold, color=RED, lw=1.6, ls="--", label="Similarity limit (95th pct.)")
    _style(a1, "Mean Tanimoto distance to the 5 most similar training compounds",
           "Number of compounds", "Applicability domain (structural similarity)")
    a1.legend(fontsize=8, frameon=False)
    inside = np.asarray(f_te["in_domain"], dtype=bool)
    err = np.asarray(abs_err_test)
    a2.scatter(d_test[inside], err[inside], s=20, color=BLUE, alpha=0.85,
               label=f"IN domain (n = {int(inside.sum())})")
    a2.scatter(d_test[~inside], err[~inside], s=24, color=RED, alpha=0.9, marker="^",
               label=f"OUT of domain (n = {int((~inside).sum())})")
    a2.axvline(threshold, color=RED, lw=1.2, ls="--")
    _style(a2, "Distance to training set", "Absolute prediction error",
           f"Test set, domain by {ad.get('method', 'similarity')}")
    a2.legend(fontsize=7.5, frameon=True, framealpha=0.9, loc="upper left")
    return _save(fig, out_dir, "06_applicability_domain.png")


def williams_plot(h_tr, z_tr, h_te, z_te, h_star: float, out_dir: str) -> str:
    """Standardized residuals against leverage with the warning leverage h*
    and the +/- 3 SD limits."""
    fig, ax = _new(6.6, 4.6)
    ax.scatter(h_tr, z_tr, s=12, color=GREY, alpha=0.5, label=f"Training (n = {len(h_tr)})")
    ax.scatter(h_te, z_te, s=22, color=BLUE, alpha=0.9, edgecolor="white", lw=0.4,
               label=f"Test (n = {len(h_te)})")
    ax.axvline(h_star, color=RED, lw=1.4, ls="--", label=f"h* = {h_star:.3f}")
    for v in (-3, 3):
        ax.axhline(v, color=RED, lw=1.0, ls=":")
    ax.axhline(0, color="black", lw=0.6)
    n_out = int(np.sum(np.asarray(h_te) > h_star))
    lim = max(3.6, float(np.max(np.abs(np.r_[z_tr, z_te]))) * 1.08)
    ax.set_ylim(-lim, lim)
    _style(ax, "Leverage (h)", "Standardized residual",
           f"Williams plot (test compounds beyond h*: {n_out})")
    ax.legend(fontsize=8, frameon=True, framealpha=0.9, loc="upper right")
    return _save(fig, out_dir, "06b_williams_plot.png")


def prediction_intervals(y_te, p_te, q: float, coverage: float, p_label: str, out_dir: str) -> str:
    order = np.argsort(p_te)
    y, p = np.asarray(y_te)[order], np.asarray(p_te)[order]
    x = np.arange(len(y))
    fig, ax = _new(7.2, 4.2)
    ax.fill_between(x, p - q, p + q, color=BLUE, alpha=0.18, label="90% prediction interval")
    ax.plot(x, p, color=BLUE, lw=1.4, label="Predicted")
    inside = np.abs(y - p) <= q
    ax.scatter(x[inside], y[inside], s=14, color=GREEN, label="Observed, inside interval")
    ax.scatter(x[~inside], y[~inside], s=18, color=RED, marker="x", label="Observed, outside")
    _style(ax, "Test compounds (sorted by prediction)", p_label,
           f"Conformal prediction intervals: coverage {coverage:.0%}, width {2 * q:.2f}")
    ax.legend(fontsize=7.5, frameon=False, ncol=2)
    return _save(fig, out_dir, "07_prediction_intervals.png")


def feature_importance(names: List[str], values: np.ndarray, title: str, out_dir: str,
                       name: str = "08_feature_importance.png", top: int = 20) -> str:
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = _new(6.4, 0.9 + 0.24 * len(order))
    ax.barh([names[i] for i in order], np.asarray(values)[order], color=BLUE)
    _style(ax, "Importance", "", title)
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, out_dir, name)


def roc_pr(y_true, prob, auc: float, ap: float, title: str, out_dir: str) -> str:
    from sklearn.metrics import precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y_true, prob)
    prec, rec, _ = precision_recall_curve(y_true, prob)
    fig, (a1, a2) = _new(9.0, 4.2, 1, 2)
    a1.plot(fpr, tpr, color=BLUE, lw=2, label=f"ROC-AUC = {auc:.3f}")
    a1.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", label="Random")
    _style(a1, "False positive rate", "True positive rate", f"ROC curve - {title}")
    a1.legend(fontsize=8, frameon=False, loc="lower right")
    a2.plot(rec, prec, color=ORANGE, lw=2, label=f"PR-AUC = {ap:.3f}")
    base = float(np.mean(y_true))
    a2.axhline(base, color=GREY, lw=1, ls="--", label=f"Active fraction = {base:.2f}")
    a2.set_ylim(0, 1.03)
    _style(a2, "Recall", "Precision", "Precision-recall curve")
    a2.legend(fontsize=8, frameon=False, loc="lower left")
    return _save(fig, out_dir, "10_classification_roc_pr.png")


def confusion(cm: np.ndarray, title: str, out_dir: str) -> str:
    fig, ax = _new(4.4, 4.0)
    ax.imshow(cm, cmap="Blues")
    labels = ["Inactive", "Active"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, fontsize=9, rotation=90, va="center")
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > thr else "black")
    ax.set_xlabel("Predicted class", fontsize=10)
    ax.set_ylabel("True class", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    return _save(fig, out_dir, "11_classification_confusion_matrix.png")
