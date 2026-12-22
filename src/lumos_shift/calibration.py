"""Calibration of detect() on no-shift batches (Part D). Owner: Ammar (C).

Reference = id_val AP images. No-shift targets = batches drawn from ood_val AP
images without repeats (repeated images look alike and cause false alarms).
Held-out images are never used here.

1. Threshold: one alpha shared by the four tests, the largest one for which
   "any test fires" happens on at most 5% of no-shift batches, at every size.
2. Severity: how far the firing test's statistic is past its alarm line,
   in units of normal (no-shift) spread: 0 at the line, rising towards 1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "results" / "calibration.json"


def no_shift_runs(reference, pool, sizes, n_batches: int, seed: int = 0,
                  with_labels: bool = True) -> pd.DataFrame:
    """Run all four tests on no-shift batches. One row per (size, batch, test)."""
    from .detector import run_tests

    rng = np.random.default_rng(seed)
    rows = []
    for size in sizes:
        n = min(int(size), len(pool))
        for b in range(n_batches):
            target = pool.subset(rng.choice(len(pool), n, replace=False))
            res = run_tests(reference, target,
                            labelled_target=target if with_labels else None)
            for test, r in res.items():
                stat = r.get("statistic")
                rows.append({"size": n, "batch": b, "test": test,
                             "p_value": float(r["p_value"]),
                             "statistic": np.nan if stat is None else float(stat)})
    return pd.DataFrame(rows)


def false_alarm_rate(runs: pd.DataFrame, alpha: float) -> pd.Series:
    """Share of no-shift batches where any test has p < alpha, per batch size."""
    min_p = runs.groupby(["size", "batch"])["p_value"].min()
    return (min_p < alpha).groupby(level="size").mean()


def pick_alpha(runs: pd.DataFrame, target_fpr: float = 0.05) -> float:
    """Largest per-test alpha that keeps false alarms <= target_fpr at every size."""
    candidates = np.unique(np.append(runs["p_value"].to_numpy(), 1.0))
    best = float(candidates[0])
    for a in candidates:
        if false_alarm_rate(runs, a).max() <= target_fpr:
            best = float(a)
    return best


def null_quantiles(runs: pd.DataFrame, alpha: float) -> dict:
    """Per test: median and (1 - alpha) quantile of the no-shift statistic."""
    out = {}
    for test, g in runs.groupby("test"):
        s = g["statistic"].dropna().to_numpy()
        if len(s) == 0:
            continue
        out[test] = {"median": float(np.median(s)),
                     "line": float(np.quantile(s, 1.0 - alpha))}
    return out


def severity(test: str, statistic, quantiles: dict) -> float:
    """0 at the alarm line; 1 - exp(-distance / normal spread) above it."""
    q = quantiles.get(test)
    if q is None or statistic is None or not np.isfinite(statistic):
        return 0.0
    spread = max(q["line"] - q["median"], 1e-9)
    past = max(0.0, float(statistic) - q["line"])
    return float(1.0 - np.exp(-past / spread))


def calibrate(runs: pd.DataFrame, target_fpr: float = 0.05) -> dict:
    alpha = pick_alpha(runs, target_fpr)
    fpr = false_alarm_rate(runs, alpha)
    return {
        "alpha_per_test": alpha,
        "target_fpr": target_fpr,
        "false_alarm_rate": {str(int(k)): float(v) for k, v in fpr.items()},
        "n_batches": int(runs.groupby("size")["batch"].nunique().min()),
        "quantiles": null_quantiles(runs, alpha),
    }


def save(cal: dict, path: str | Path = DEFAULT_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cal, indent=2))


def load(path: str | Path | None = None) -> dict | None:
    p = Path(path) if path is not None else DEFAULT_PATH
    return json.loads(p.read_text()) if p.exists() else None
