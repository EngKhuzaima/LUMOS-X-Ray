"""Calibration: threshold keeps false alarms <= 5%, severity mapping, detect() uses both."""
import warnings

import numpy as np
import pandas as pd
import pytest

from lumos_shift import calibration as calib
from lumos_shift import detector
from lumos_shift.mock import make_mock_pair

TESTS = ("covariate", "label", "concept", "spurious")


def _runs(n_batches=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"size": size, "batch": b, "test": t, "p_value": rng.uniform(),
             "statistic": rng.normal()}
            for size in (20, 50) for b in range(n_batches) for t in TESTS]
    return pd.DataFrame(rows)


def test_pick_alpha_keeps_false_alarms_at_five_percent():
    runs = _runs()
    a = calib.pick_alpha(runs, 0.05)
    assert calib.false_alarm_rate(runs, a).max() <= 0.05
    bigger = runs["p_value"][runs["p_value"] > a].min()
    assert calib.false_alarm_rate(runs, bigger + 1e-12).max() > 0.05
    # 4 independent uniform tests: about 1 - 0.95 ** (1/4) = 0.0127 each
    assert 0.005 < a < 0.025


def test_severity_is_zero_at_the_line_and_grows():
    q = {"covariate": {"median": 1.0, "line": 2.0}}
    s = [calib.severity("covariate", x, q) for x in (0.5, 2.0, 3.0, 5.0)]
    assert s[0] == 0.0 and s[1] == 0.0
    assert 0 < s[2] < s[3] < 1
    assert calib.severity("covariate", None, q) == 0.0
    assert calib.severity("spurious", 9.0, q) == 0.0


def _fake(p, stat):
    def test(reference, target, model=None, labelled_target=None):
        return {"p_value": p, "statistic": stat, "attributes": []}
    return test


def test_detect_uses_calibrated_alpha_and_severity(monkeypatch):
    pair = make_mock_pair("none", 0.0, seed=0)
    cal = {"alpha_per_test": 0.03,
           "quantiles": {"covariate": {"median": 1.0, "line": 2.0}}}
    tests = {n: _fake(1.0, 0.0) for n in TESTS}
    tests["covariate"] = _fake(0.02, 3.0)      # fires at 0.03, not at 0.0125
    monkeypatch.setattr(detector, "TESTS", tests)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = detector.detect(*pair)
        out = detector.detect(*pair, calibration=cal)
    assert plain["shift_type"] == "none"
    assert out["shift_type"] == "covariate"
    assert out["severity"] == pytest.approx(1 - np.exp(-1.0))


def test_no_shift_runs_on_mock_draws_without_repeats():
    ref, pool = make_mock_pair("none", 0.0, n_ref=120, n_tgt=60, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = calib.no_shift_runs(ref, pool, sizes=(20, 500), n_batches=2, seed=0)
    assert set(runs["size"]) == {20, 60}          # 500 is capped at the pool size
    assert set(runs["test"]) == set(TESTS)
    assert len(runs) == 2 * 2 * len(TESTS)
    cal = calib.calibrate(runs)
    assert 0 < cal["alpha_per_test"] <= 1


def test_saved_calibration_is_complete_and_keeps_five_percent():
    cal = calib.load()
    assert cal is not None, "results/calibration.json is missing"
    assert 0 < cal["alpha_per_test"] < 0.05
    assert max(cal["false_alarm_rate"].values()) <= cal["target_fpr"]
    assert set(cal["quantiles"]) == set(TESTS)
    assert all(q["line"] > q["median"] for q in cal["quantiles"].values())
