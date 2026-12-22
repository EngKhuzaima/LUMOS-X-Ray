"""detect(): the shift-identification method (Part D).

Owner: Ammar (C) for this file (decision rule, calibration, severity).
The four per-factor tests live in their owners' files:
    tests_covariate.test_covariate  -> Jawad (A)
    tests_label.test_label          -> Khuzaima (B)
    tests_label.test_concept        -> Khuzaima (B)
    tests_spurious.test_spurious    -> Ammar (C)
A test that is not implemented yet is replaced by a dummy ("no shift"), so
detect() always runs and nobody waits for anybody.
"""
from __future__ import annotations

import warnings

import numpy as np

from .contracts import validate_detect_output, validate_test_output
from . import calibration as calib, tests_covariate, tests_label, tests_spurious
from .stats import bbse_weights, fit_pca, mmd_test

ALPHA = 0.05
TESTS = {
    "covariate": tests_covariate.test_covariate,
    "label": tests_label.test_label,
    "concept": tests_label.test_concept,
    "spurious": tests_spurious.test_spurious,
}
ALPHA_PER_TEST = ALPHA / len(TESTS)   # Bonferroni; used when no calibration is given


def _dummy(name: str) -> dict:
    return {"p_value": 1.0, "statistic": 0.0, "attributes": [], "dummy": True}


def run_tests(reference, target, model=None, labelled_target=None) -> dict:
    results = {}
    for name, fn in TESTS.items():
        try:
            out = fn(reference, target, model=model,
                     labelled_target=labelled_target)
            results[name] = validate_test_output(out)
        except NotImplementedError:
            results[name] = _dummy(name)
    dummies = [n for n, r in results.items() if r.get("dummy")]
    if dummies:
        warnings.warn(f"detect(): dummy tests in use for {dummies}", stacklevel=2)
    return results


def class_mix_explains(reference, target, seed: int = 0,
                       alpha: float = ALPHA_PER_TEST) -> bool:
    """Give the reference the estimated target class mix (BBSE) and repeat the MMD.
    True if the gap is gone. Images are picked without repeats: repeated images
    make a group look more alike than it is, and the gap never closes."""
    if reference.y is None:
        return False
    mix = bbse_weights(reference.y, reference.pred, target.pred)["target_mix"]
    have = np.bincount(reference.y, minlength=len(mix))
    need = mix > 0
    size = min(len(target), int((have[need] / mix[need]).min()))
    if size < 20:
        return False
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(reference.y == k),
                                     min(int(round(size * m)), have[k]), replace=False)
                          for k, m in enumerate(mix)])
    pca = fit_pca(np.vstack([reference.z[idx], target.z]), seed=seed)
    return mmd_test(pca.transform(reference.z[idx]), pca.transform(target.z),
                    n_perm=200, seed=seed)["p_value"] >= alpha


def detect(reference, target, model=None, labelled_target=None,
           calibration: dict | None = None) -> dict:
    """Returns shift_detected, p_value, severity, implicated_attributes,
    shift_type in {none, covariate, label, concept, spurious, mixed},
    plus 'tests' (each test's raw output) for analysis.
    calibration: output of calibration.calibrate() (calibration.load()). Without it
    each test uses alpha 0.05/4 and severity is a rough 1 - p."""
    alpha = calibration["alpha_per_test"] if calibration else ALPHA_PER_TEST
    results = run_tests(reference, target, model, labelled_target)
    fired = [n for n, r in results.items() if r["p_value"] < alpha]

    # A label shift also moves P(X), so "covariate" fires with it. If the new
    # class mix alone explains the moved images, keep "label" and drop "covariate".
    # An alarm is already raised here, so label evidence at plain ALPHA is enough.
    if "covariate" in fired and results["label"]["p_value"] < ALPHA:
        if class_mix_explains(reference, target, alpha=alpha):
            fired = [n for n in TESTS if n == "label" or (n in fired and n != "covariate")]

    if not fired:
        shift_type = "none"
    elif len(fired) == 1:
        shift_type = fired[0]
    else:
        shift_type = "mixed"

    min_p = min(r["p_value"] for r in results.values())
    p_value = min(1.0, min_p * len(results))
    if shift_type == "none":
        severity = 0.0
    elif calibration:   # firing test's statistic mapped to 0-1 with no-shift quantiles
        severity = max(calib.severity(n, results[n]["statistic"], calibration["quantiles"])
                       for n in fired)
    else:
        severity = float(min(1.0, 1.0 - p_value))
    attributes = [a for n in fired for a in results[n]["attributes"]]
    if labelled_target is None:
        attributes.append("concept shift cannot be ruled out without labels")

    out = {
        "shift_detected": shift_type != "none",
        "p_value": float(p_value),
        "severity": severity,
        "implicated_attributes": attributes,
        "shift_type": shift_type,
        "tests": results,
    }
    return validate_detect_output(out)
