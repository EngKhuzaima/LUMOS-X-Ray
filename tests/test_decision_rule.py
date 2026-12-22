"""detect()'s decision rule, checked with fake per-factor tests whose p-values we choose."""
import warnings

import pytest

from lumos_shift import detector
from lumos_shift.mock import make_mock_pair


def _fake(p, attrs=()):
    def test(reference, target, model=None, labelled_target=None):
        return {"p_value": p, "statistic": 1 - p, "attributes": list(attrs)}
    return test


def _not_ready(reference, target, model=None, labelled_target=None):
    raise NotImplementedError


@pytest.fixture
def pair():
    return make_mock_pair("none", 0.0, seed=0)


def _detect(monkeypatch, pair, **ps):
    tests = {name: _fake(1.0) for name in ("covariate", "label", "concept", "spurious")}
    tests.update(ps)
    monkeypatch.setattr(detector, "TESTS", tests)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return detector.detect(*pair)


def test_nothing_fires_means_none(monkeypatch, pair):
    out = _detect(monkeypatch, pair)
    assert out["shift_type"] == "none" and out["shift_detected"] is False
    assert out["severity"] == 0.0 and out["p_value"] == 1.0


def test_one_firing_test_names_the_type(monkeypatch, pair):
    out = _detect(monkeypatch, pair, label=_fake(1e-4, ["osteoporosis 0.60"]))
    assert out["shift_type"] == "label" and out["shift_detected"] is True
    assert "osteoporosis 0.60" in out["implicated_attributes"]
    assert out["p_value"] == pytest.approx(4e-4)          # Bonferroni over 4 tests


def test_two_firing_tests_mean_mixed(monkeypatch, pair):
    out = _detect(monkeypatch, pair, covariate=_fake(1e-3, ["contrast"]),
                  spurious=_fake(1e-3, ["top-left corner"]))
    assert out["shift_type"] == "mixed"
    assert {"contrast", "top-left corner"} <= set(out["implicated_attributes"])


def test_threshold_is_alpha_over_four(monkeypatch, pair):
    assert _detect(monkeypatch, pair, covariate=_fake(0.012))["shift_type"] == "covariate"
    assert _detect(monkeypatch, pair, covariate=_fake(0.013))["shift_type"] == "none"


def test_not_ready_tests_become_dummies(monkeypatch, pair):
    out = _detect(monkeypatch, pair, covariate=_fake(1e-5), label=_not_ready)
    assert out["shift_type"] == "covariate"
    assert out["tests"]["label"]["dummy"] is True


def test_overall_p_value_agrees_with_decision(monkeypatch, pair):
    for p in [1e-6, 0.005, 0.0124, 0.0126, 0.2, 1.0]:
        out = _detect(monkeypatch, pair, concept=_fake(p))
        assert out["shift_detected"] == (out["p_value"] < detector.ALPHA)
