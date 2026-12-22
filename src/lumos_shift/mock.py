"""Mock (fake) embeddings so every member can build and test from day one.

Owner: Ammar (C). Used by everyone until the real embeddings exist.

make_mock_pair(family, severity) returns (reference, target) Batches whose
shift is known exactly:
    none        target drawn from the same distribution as reference
    covariate   every target embedding moved along one fixed direction
    label       target class mix moved towards 5/15/80 (osteoporosis-heavy)
    concept     same images, but a fraction of target labels moved one class up
    spurious    one "marker" dimension agrees with osteoporosis in reference
                (q = severity) but is random in target (same marker rate)
severity is in [0, 1]; 0 means no shift.
"""
from __future__ import annotations

import numpy as np

from .contracts import N_CLASSES
from .tests_spurious import OccBatch

REF_PRIOR = np.array([289, 291, 223]) / 803          # real LUMOS class mix
LABEL_TARGET_PRIOR = np.array([0.05, 0.15, 0.80])
DIM = 32
MARKER_DIM = DIM - 1
MARKER_STRENGTH = 3.0


def _class_means(dim: int) -> np.ndarray:
    means = np.zeros((N_CLASSES, dim))
    for k in range(N_CLASSES):
        means[k, k] = 1.5
    return means


def _posterior(z: np.ndarray, prior: np.ndarray, use_marker: bool) -> np.ndarray:
    """Bayes posterior under the reference model = the mock 'classifier'."""
    means = _class_means(z.shape[1])
    feat = z.copy()
    feat[:, MARKER_DIM] = 0.0
    logits = -0.5 * ((feat[:, None, :] - means[None]) ** 2).sum(-1) + np.log(prior)
    if use_marker:
        logits[:, 2] += MARKER_STRENGTH * z[:, MARKER_DIM]
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def _occluded(z, prior, use_marker: bool) -> np.ndarray:
    """(n, 9, 3) outputs with one of 9 regions hidden: region 0 holds the
    marker, regions 1-3 hold most of one class's bone signal, the rest nothing."""
    out = []
    for region in range(9):
        hidden = z.copy()
        if region == 0:
            hidden[:, MARKER_DIM] = 0.0
        elif region <= N_CLASSES:
            hidden[:, region - 1] *= 0.3
        out.append(_posterior(hidden, prior, use_marker))
    return np.stack(out, axis=1)


def _draw(n, prior, rng, marker=None):
    y = rng.choice(N_CLASSES, size=n, p=prior)
    z = _class_means(DIM)[y] + rng.normal(size=(n, DIM))
    z[:, MARKER_DIM] = 0.0 if marker is None else marker(y)
    return z, y


def make_mock_pair(family: str = "none", severity: float = 0.0,
                   n_ref: int = 300, n_tgt: int = 100, seed: int = 0):
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be in [0, 1]")
    rng = np.random.default_rng(seed)
    spurious = family == "spurious"

    if spurious:
        q = 0.5 + 0.5 * severity                 # 0.5 = no shortcut
        def ref_marker(y):
            agree = rng.random(len(y)) < q
            return np.where(agree, (y == 2), (y != 2)).astype(float)
        z_r, y_r = _draw(n_ref, REF_PRIOR, rng, ref_marker)
        rate = z_r[:, MARKER_DIM].mean()
        z_t, y_t = _draw(n_tgt, REF_PRIOR, rng,
                         lambda y: (rng.random(len(y)) < rate).astype(float))
    else:
        z_r, y_r = _draw(n_ref, REF_PRIOR, rng)
        prior_t = REF_PRIOR
        if family == "label":
            prior_t = (1 - severity) * REF_PRIOR + severity * LABEL_TARGET_PRIOR
        z_t, y_t = _draw(n_tgt, prior_t, rng)
        if family == "covariate":
            direction = np.random.default_rng(12345).normal(size=DIM)
            direction[MARKER_DIM] = 0.0
            direction /= np.linalg.norm(direction)
            z_t = z_t + 2.0 * severity * direction
        elif family == "concept":
            flip = (rng.random(n_tgt) < severity) & (y_t < 2)
            y_t = np.where(flip, y_t + 1, y_t)
        elif family not in ("none", "label"):
            raise ValueError(f"unknown family {family!r}")

    p_r = _posterior(z_r, REF_PRIOR, spurious)
    p_t = _posterior(z_t, REF_PRIOR, spurious)
    meta = {"family": family, "severity": severity, "seed": seed, "mock": True}
    reference = OccBatch(z=z_r, probs=p_r, y=y_r, occ=_occluded(z_r, REF_PRIOR, spurious),
                         meta={"role": "reference", **meta})
    target = OccBatch(z=z_t, probs=p_t, y=y_t, occ=_occluded(z_t, REF_PRIOR, spurious),
                      meta={"role": "target", **meta})
    return reference, target
