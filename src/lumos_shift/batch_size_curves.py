"""Part C plot: detection rate against batch size, shared by all families. Owner: Ammar (C).

A case is one line of the experiment: which reference to use and how to draw a
target batch of n images. Every detector sees the same batches. Any results
table with the columns detector, family, severity, batch_size, detection_rate
can be plotted, so each member can run their own families and stack the tables.

No-shift rows have family "none". Their severity is the severity of the shift
they belong to when that shift has its own model (spurious), else "none".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .contracts import Batch
from .spurious_models import SEVERITIES, compose_batch, load_outputs
from .shifts_spurious import assign_markers
from .stats import (bbsd_test, bbse_weights, classifier_test, fit_pca, ks_test,
                    mmd_test)
from .tests_spurious import test_spurious as spurious_test

DETECTORS = ("MMD", "KS", "C2ST", "BBSD", "BBSE", "test_spurious")


@dataclass
class Case:
    family: str
    severity: str
    reference: Batch
    draw: Callable[[int, np.random.Generator], Batch]     # (n, rng) -> target batch


# ----------------------------------------------------------------- running the detectors
def bbse_null(reference: Batch, n: int, n_null: int, seed: int) -> np.ndarray:
    """BBSE distances |w - 1| when nothing shifted: both groups redrawn from the reference."""
    rng = np.random.default_rng(seed)
    m, out = len(reference), np.empty(n_null)
    for i in range(n_null):
        a, b = rng.integers(m, size=m), rng.integers(m, size=n)
        w = bbse_weights(reference.y[a], reference.pred[a], reference.pred[b])["weights"]
        out[i] = np.linalg.norm(w - 1.0)
    return out


def p_values(reference: Batch, target: Batch, null: np.ndarray, pca_dim: int = 32,
             n_perm: int = 200, seed: int = 0) -> dict:
    """One p-value per detector for one target batch."""
    pca = fit_pca(np.vstack([reference.z, target.z]), dim=pca_dim)
    a, b = pca.transform(reference.z), pca.transform(target.z)
    dist = np.linalg.norm(bbse_weights(reference.y, reference.pred, target.pred)["weights"] - 1.0)
    out = {
        "MMD": mmd_test(a, b, n_perm=n_perm, seed=seed)["p_value"],
        "KS": ks_test(a, b)["p_value"],
        "C2ST": classifier_test(a, b, seed=seed)["p_value"],
        "BBSD": bbsd_test(reference.probs, target.probs)["p_value"],
        "BBSE": (1 + int((null >= dist).sum())) / (len(null) + 1),
    }
    if getattr(target, "occ", None) is not None:
        out["test_spurious"] = spurious_test(reference, target, n_perm=n_perm, seed=seed)["p_value"]
    return out


def _one_point(case: Case, n: int, n_batches: int, alpha: float, pca_dim: int,
               n_perm: int, seed: int) -> list[dict]:
    if case.reference.meta.get("pool") == "heldout":
        raise PermissionError("held-out patients are only for the final exam")
    rng = np.random.default_rng([seed, n])
    null = bbse_null(case.reference, n, n_null=500, seed=seed + n)
    hits = pd.DataFrame([p_values(case.reference, case.draw(n, rng), null, pca_dim, n_perm, b)
                         for b in range(n_batches)]) < alpha
    return [{"detector": d, "family": case.family, "severity": case.severity,
             "batch_size": n, "n_batches": n_batches, "detection_rate": rate,
             "detection_std": float(np.sqrt(rate * (1 - rate) / n_batches))}
            for d, rate in hits.mean().items()]


def run_curves(cases, batch_sizes, n_batches: int = 100, alpha: float = 0.05,
               pca_dim: int = 32, n_perm: int = 200, seed: int = 42,
               n_jobs: int = 1) -> pd.DataFrame:
    """Detection rate of every detector, for every case and batch size."""
    from joblib import Parallel, delayed

    rows = Parallel(n_jobs=n_jobs, verbose=5 if n_jobs != 1 else 0)(
        delayed(_one_point)(c, int(n), n_batches, alpha, pca_dim, n_perm, seed)
        for c in cases for n in batch_sizes)
    return pd.DataFrame([r for point in rows for r in point])


# ----------------------------------------------------------------- spurious family
class _SpuriousDraw:
    """Target patients without repeats; the marker follows the label or is random."""

    def __init__(self, m0, m1, q, rate, broken):
        self.m0, self.m1, self.q, self.rate, self.broken = m0, m1, q, rate, broken

    def __call__(self, n, rng):
        idx = rng.choice(len(self.m0), size=n, replace=False)
        marks = assign_markers(self.m0.y[idx], self.q, seed=int(rng.integers(1e9)),
                               keep_rate=self.rate if self.broken else None)
        return compose_batch(self.m0, self.m1, idx, marks)


def spurious_cases(out_dir: str | Path, qs) -> list[Case]:
    """Shift and no-shift case per q, from the files saved by spurious_models.run_all."""
    cases = []
    for severity, q in zip(SEVERITIES, qs):
        r0, r1, rt = load_outputs(out_dir, q, "reference")
        t0, t1, _ = load_outputs(out_dir, q, "target")
        marks, train = rt["marker"].to_numpy(dtype=bool), (rt["role"] == "train").to_numpy()
        # the model has memorised its training images, so they are not a fair reference
        rows = np.flatnonzero(~train)
        ref = compose_batch(r0, r1, rows, marks[rows])
        rate = float(marks[train].mean())
        cases += [Case("spurious", severity, ref, _SpuriousDraw(t0, t1, q, rate, True)),
                  Case("none", severity, ref, _SpuriousDraw(t0, t1, q, rate, False))]
    return cases


# ----------------------------------------------------------------- plot
STYLE = {"MMD": ("#2a78d6", "o"), "KS": ("#1baf7a", "s"), "C2ST": ("#eda100", "^"),
         "BBSD": ("#008300", "D"), "BBSE": ("#4a3aa7", "v"), "test_spurious": ("#e34948", "X")}


def plot_family(df: pd.DataFrame, family: str, out_path: str | Path,
                names: dict | None = None, alpha: float = 0.05) -> Path:
    """Top row: the shift, one panel per severity. Bottom row: false alarms without a shift."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sevs = [s for s in SEVERITIES if ((df.family == family) & (df.severity == s)).any()]
    if not sevs:
        raise ValueError(f"no rows for family {family!r}")
    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(2, len(sevs), figsize=(3.6 * len(sevs) + 1.4, 6.2),
                             sharex=True, sharey=True, squeeze=False)
    sizes = sorted(df.batch_size.unique())
    for j, sev in enumerate(sevs):
        own = df[(df.family == "none") & (df.severity == sev)]
        none = own if len(own) else df[(df.family == "none") & (df.severity == "none")]
        for ax, part in ((axes[0, j], df[(df.family == family) & (df.severity == sev)]),
                         (axes[1, j], none)):
            for det, (color, marker) in STYLE.items():
                s = part[part.detector == det].sort_values("batch_size")
                if len(s):
                    ax.errorbar(s.batch_size, 100 * s.detection_rate, yerr=100 * s.detection_std,
                                color=color, marker=marker, ms=7, lw=2, elinewidth=1,
                                mec="white", mew=0.8, label=det)
            ax.axhline(100 * alpha, color=muted, lw=1, ls="--",
                       label=f"{100 * alpha:.0f}% line")
            ax.set_xscale("log")
            ax.set_xticks(sizes, [str(n) for n in sizes])
            ax.minorticks_off()
            ax.set_ylim(-3, 103)
            ax.grid(axis="y", color="#e1e0d9", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=muted, length=0)
        axes[0, j].set_title((names or {}).get(sev, sev), color=ink, fontsize=11)
        axes[1, j].set_title("no shift (false alarms)", color=muted, fontsize=10)
        axes[1, j].set_xlabel("batch size (images)", color=muted)
    axes[0, 0].set_ylabel("shift detected (% of batches)", color=muted)
    axes[1, 0].set_ylabel("false alarms (% of batches)", color=muted)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", frameon=False, title="Detector")
    fig.suptitle(f"Detection rate against batch size: {family} shift", color=ink, x=0.06,
                 ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1 - 1.5 / fig.get_figwidth(), 1))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
