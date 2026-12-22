"""Part E evaluation metrics. Owner: Ammar (C).

All functions take plain arrays so they work on any folder of batches
(our own held-out batches or instructor-provided ones).
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from .contracts import SHIFT_TYPES


def detection_auroc(is_shifted: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(is_shifted, score))


def tpr_at_fpr(is_shifted: np.ndarray, score: np.ndarray, fpr: float = 0.05) -> float:
    f, t, _ = roc_curve(is_shifted, score)
    return float(np.interp(fpr, f, t))


def type_macro_f1(true_type, pred_type, labels=None) -> float:
    """Macro-F1 over shift types. labels: the types to average over (default: all)."""
    return float(f1_score(true_type, pred_type, labels=list(labels or SHIFT_TYPES),
                          average="macro", zero_division=0))


def severity_spearman(true_severity, pred_severity) -> float:
    return float(stats.spearmanr(true_severity, pred_severity).statistic)


def score_vs_accuracy_drop(score, acc_drop) -> float:
    return float(stats.spearmanr(score, acc_drop).statistic)


def mean_std(values) -> str:
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.3f}"


def _safe(fn, *args) -> float:
    try:
        v = fn(*args)
    except ValueError:
        return float("nan")
    return float(v) if np.isfinite(v) else float("nan")


def batch_metrics(df) -> dict:
    """The five Part E numbers for one set of batches (rows of run_exam's table)."""
    shifted = (df["true_type"] != "none").to_numpy().astype(int)
    true_types = [t for t in SHIFT_TYPES if t in set(df["true_type"])]
    return {
        "auroc": _safe(detection_auroc, shifted, df["score"]),
        "tpr_at_5fpr": _safe(tpr_at_fpr, shifted, df["score"]),
        "type_macro_f1": type_macro_f1(df["true_type"], df["pred_type"], true_types),
        "severity_spearman": _safe(severity_spearman, df["true_severity"], df["pred_severity"]),
        "score_vs_acc_drop": _safe(score_vs_accuracy_drop, df["score"], df["acc_drop"]),
    }


def summarize(df):
    """Per-draw metrics, mean +- std over draws, and the same metrics on all batches pooled."""
    import pandas as pd

    per_draw = pd.DataFrame([{"draw": d, **batch_metrics(g)} for d, g in df.groupby("draw")])
    cols = [c for c in per_draw.columns if c != "draw"]
    table = pd.DataFrame({
        "mean +- std over draws": [mean_std(per_draw[c].dropna()) for c in cols],
        "all batches pooled": [round(v, 3) for v in batch_metrics(df).values()],
    }, index=cols)
    return per_draw, table
