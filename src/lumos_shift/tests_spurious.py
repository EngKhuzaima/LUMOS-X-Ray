"""Detector test for SPURIOUS (shortcut) shift. Owner: Ammar (C).

Idea: hide one region of the X-ray at a time. For every region we get
    effect = what the region adds to the prediction (full minus hidden)
    rest   = what the model says from the rest of the image (region hidden)
When a shortcut works, the two agree: the marker says "osteoporosis" on the
images whose bones also say "osteoporosis". When the shortcut breaks, the marker
lands on random images and that agreement drops. The region with the biggest
drop is named in "attributes".

Why not the simpler plan (docs 5.5: pick the region with the largest effect,
count changed predictions)? On mock data it missed most shifts and often picked
the wrong region, because a strong marker and the bones say the same thing in
the reference, so hiding the marker changes few predictions there.

No target labels are used. A change of class mix also moves the agreement, so if
the predicted classes changed, the reference is first resampled to the estimated
target mix (BBSE).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .contracts import Batch
from .stats import bbse_weights, importance_resample, prediction_shift_test

MIN_EFFECT = 0.02     # if no region changes the output more than this, nothing to test
MIN_SHARE = 0.5       # test only regions with at least half the effect of the strongest one:
                      # a shortcut is something the model relies on a lot, and fewer
                      # regions means more power. Chosen on reference/target patients.


@dataclass
class OccBatch(Batch):
    """Batch plus occ (n, regions, 3): softmax outputs with one region hidden."""
    occ: Optional[np.ndarray] = None

    def __post_init__(self):
        super().__post_init__()
        if self.occ is not None and (self.occ.ndim != 3 or len(self.occ) != len(self)):
            raise ValueError("occ must be (n, regions, classes)")

    def subset(self, idx):
        b = super().subset(idx)
        return OccBatch(b.z, b.probs, b.y, b.images, b.patient_id, b.meta,
                        None if self.occ is None else self.occ[np.asarray(idx)])


def _logits(p):
    logp = np.log(np.clip(p, 1e-4, 1.0))
    return logp - logp.mean(axis=-1, keepdims=True)


def _effect_and_rest(batch):
    rest = _logits(batch.occ)
    return _logits(batch.probs)[:, None] - rest, rest


def _agreement(effect, rest):
    """Correlation between effect and rest, one number per region."""
    e, r = effect - effect.mean(axis=0), rest - rest.mean(axis=0)
    return (e * r).sum(axis=(0, 2)) / (
        np.sqrt((e ** 2).sum(axis=(0, 2)) * (r ** 2).sum(axis=(0, 2))) + 1e-9)


def region_name(k: int, n_regions: int) -> str:
    grid = round(n_regions ** 0.5)
    if grid * grid != n_regions:
        return f"region {k}"
    row, col = divmod(k, grid)
    if row in (0, grid - 1) and col in (0, grid - 1):
        return f"{'top' if row == 0 else 'bottom'}-{'left' if col == 0 else 'right'} corner"
    return f"region row {row + 1}, column {col + 1} of {grid}x{grid}"


def test_spurious(reference, target, model=None, labelled_target=None,
                  n_perm: int = 500, seed: int = 0) -> dict:
    if getattr(reference, "occ", None) is None or getattr(target, "occ", None) is None:
        return {"p_value": 1.0, "statistic": 0.0, "attributes": [], "skipped": "no occlusion outputs"}

    # only when the predicted classes changed: resampling repeats images, which
    # causes false alarms if it is done every time
    if (reference.y is not None and
            prediction_shift_test(reference.pred, target.pred)["p_value"] < 0.05):
        w = bbse_weights(reference.y, reference.pred, target.pred)["weights"]
        reference = reference.subset(importance_resample(len(reference), w[reference.y], seed=seed))

    (er, rr), (et, rt) = _effect_and_rest(reference), _effect_and_rest(target)
    size = np.sqrt((er ** 2).sum(axis=-1)).mean(axis=0)
    used = np.flatnonzero((size > MIN_EFFECT) & (size >= MIN_SHARE * size.max()))
    if not len(used):
        return {"p_value": 1.0, "statistic": 0.0, "attributes": []}
    effect = np.concatenate([er, et])[:, used]
    rest = np.concatenate([rr, rt])[:, used]
    n = len(er)

    def drop(order):
        a, b = order[:n], order[n:]
        return _agreement(effect[a], rest[a]) - _agreement(effect[b], rest[b])

    rng = np.random.default_rng(seed)
    observed = drop(np.arange(len(effect)))
    null = np.array([drop(rng.permutation(len(effect))) for _ in range(n_perm)])
    spread = null.std(axis=0) + 1e-9
    score = observed / spread
    best = int(score.argmax())
    # the largest score over all regions is compared with the largest one per
    # shuffle, so looking at many regions does not add false alarms
    p = (1 + int(((null / spread).max(axis=1) >= score[best]).sum())) / (n_perm + 1)
    return {"p_value": float(p), "statistic": float(observed[best]),
            "attributes": [region_name(int(used[best]), target.occ.shape[1])]}


test_spurious.__test__ = False
