"""Shared statistical tools used by baselines and detector tests.

Owner: Ammar (C). A and B import from here; ask C before changing a signature.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .contracts import N_CLASSES


# ---------------------------------------------------------------- embeddings
def fit_pca(z_ref: np.ndarray, dim: int = 32, seed: int = 0) -> PCA:
    dim = min(dim, z_ref.shape[0], z_ref.shape[1])
    return PCA(n_components=dim, random_state=seed).fit(z_ref)


def _rbf(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def mmd2_unbiased(kxx, kyy, kxy) -> float:
    m, n = len(kxx), len(kyy)
    sxx = (kxx.sum() - np.trace(kxx)) / (m * (m - 1))
    syy = (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
    return float(sxx + syy - 2 * kxy.mean())


def mmd_test(x: np.ndarray, y: np.ndarray, n_perm: int = 500,
             seed: int = 0) -> dict:
    """Two-sample MMD test, RBF kernel with the median-distance heuristic.
    Returns {'statistic': MMD^2, 'p_value': permutation p-value}."""
    rng = np.random.default_rng(seed)
    xy = np.vstack([x, y])
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    med = np.median(d2[np.triu_indices(len(xy), 1)])
    gamma = 1.0 / max(med, 1e-12)
    k = _rbf(xy, xy, gamma)
    m = len(x)

    def stat(idx):
        a, b = idx[:m], idx[m:]
        return mmd2_unbiased(k[np.ix_(a, a)], k[np.ix_(b, b)], k[np.ix_(a, b)])

    idx = np.arange(len(xy))
    observed = stat(idx)
    null = np.array([stat(rng.permutation(idx)) for _ in range(n_perm)])
    p = (1 + (null >= observed).sum()) / (n_perm + 1)
    return {"statistic": observed, "p_value": float(p)}


def ks_test(x: np.ndarray, y: np.ndarray) -> dict:
    """Per-dimension KS tests, Bonferroni-corrected minimum p-value."""
    ps = np.array([stats.ks_2samp(x[:, j], y[:, j]).pvalue
                   for j in range(x.shape[1])])
    return {"statistic": float(1 - ps.min()),
            "p_value": float(min(1.0, ps.min() * len(ps))),
            "per_dim_p": ps}


def classifier_test(x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Classifier two-sample test: can logistic regression tell x from y?
    One-sided binomial test of 5-fold CV accuracy against chance (0.5).

    The larger sample is randomly cut down to the size of the smaller one.
    Without this, 300 reference vs 100 target makes 'always say reference'
    score 0.75, logistic regression rarely beats it, and the test almost never
    fires (measured: 0% on full-severity mock label shift).

    Caveat: CV folds are not independent, so the binomial p-value is slightly
    optimistic (measured false-alarm rate 0.08 at alpha 0.05 on mock no-shift
    pairs). Report the empirical no-shift rate next to C2ST results."""
    rng = np.random.default_rng(seed)
    n = int(min(len(x), len(y)))
    x = x[rng.choice(len(x), size=n, replace=False)]
    y = y[rng.choice(len(y), size=n, replace=False)]
    data = np.vstack([x, y])
    lab = np.r_[np.zeros(n), np.ones(n)]
    cv = StratifiedKFold(n_splits=min(5, n), shuffle=True, random_state=seed)
    pred = cross_val_predict(LogisticRegression(max_iter=1000), data, lab, cv=cv)
    correct = int((pred == lab).sum())
    p = stats.binomtest(correct, len(data), 0.5, alternative="greater").pvalue
    return {"statistic": correct / len(data), "p_value": float(p)}


# ------------------------------------------------------------ model outputs
def bbsd_test(probs_ref: np.ndarray, probs_tgt: np.ndarray) -> dict:
    """BBSD: KS test on each softmax output, Bonferroni-corrected."""
    return ks_test(probs_ref, probs_tgt)


def bbse_weights(y_val: np.ndarray, pred_val: np.ndarray,
                 pred_tgt: np.ndarray, ridge: float = 1e-3) -> dict:
    """BBSE (Lipton et al. 2018). Confusion matrix C[i, j] = P(pred=i, y=j)
    on labelled reference data; mu[i] = P(pred=i) on the target.
    w = C^-1 mu estimates q(y)/p(y). Returns weights and the target class mix."""
    k = N_CLASSES
    c = np.zeros((k, k))
    np.add.at(c, (pred_val, y_val), 1.0)
    c /= len(y_val)
    mu = np.bincount(pred_tgt, minlength=k) / len(pred_tgt)
    w = np.linalg.solve(c + ridge * np.eye(k), mu)
    w = np.clip(w, 0.0, None)
    p_src = np.bincount(y_val, minlength=k) / len(y_val)
    q = w * p_src
    q = q / q.sum() if q.sum() > 0 else p_src
    w = np.divide(q, p_src, out=np.ones(k), where=p_src > 0)
    return {"weights": w, "target_mix": q, "source_mix": p_src}


def prediction_shift_test(pred_ref: np.ndarray, pred_tgt: np.ndarray) -> dict:
    """Chi-square test: did the distribution of predicted classes change?"""
    k = N_CLASSES
    table = np.vstack([np.bincount(pred_ref, minlength=k),
                       np.bincount(pred_tgt, minlength=k)]) + 0.5
    chi2, p, _, _ = stats.chi2_contingency(table)
    return {"statistic": float(chi2), "p_value": float(p)}


def importance_resample(n: int, weights_per_item: np.ndarray,
                        seed: int = 0) -> np.ndarray:
    """Indices drawn with probability proportional to the given weights
    (used to reweight the reference by BBSE weights before re-testing)."""
    rng = np.random.default_rng(seed)
    p = np.asarray(weights_per_item, dtype=float)
    p = p / p.sum()
    return rng.choice(len(p), size=n, replace=True, p=p)


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())
