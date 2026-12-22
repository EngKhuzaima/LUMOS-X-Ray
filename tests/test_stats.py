import numpy as np

from lumos_shift import stats
from lumos_shift.mock import make_mock_pair


def test_mmd_quiet_without_shift_and_loud_with_shift():
    r, t = make_mock_pair("none", 0.0, seed=1)
    assert stats.mmd_test(r.z, t.z, n_perm=200)["p_value"] > 0.01
    r, t = make_mock_pair("covariate", 1.0, seed=1)
    assert stats.mmd_test(r.z, t.z, n_perm=200)["p_value"] < 0.01


def test_bbse_recovers_label_shift():
    r, t = make_mock_pair("label", 1.0, n_ref=2000, n_tgt=2000, seed=2)
    est = stats.bbse_weights(r.y, r.pred, t.pred)
    assert abs(est["target_mix"][2] - 0.80) < 0.08


def test_prediction_shift_test():
    r, t = make_mock_pair("label", 1.0, seed=3)
    assert stats.prediction_shift_test(r.pred, t.pred)["p_value"] < 0.01


def test_classifier_test_runs():
    r, t = make_mock_pair("covariate", 1.0, seed=4)
    assert stats.classifier_test(r.z, t.z)["p_value"] < 0.05


def test_classifier_test_has_power_despite_unequal_sizes():
    # 300 vs 100: before balancing, this fired in 2% of seeds (MMD: 100%)
    hits = [stats.classifier_test(*(lambda r, t: (r.z, t.z))(
        *make_mock_pair("covariate", 0.5, seed=s)), seed=s)["p_value"] < 0.05
        for s in range(20)]
    assert np.mean(hits) >= 0.7


def test_classifier_test_quiet_without_shift():
    hits = [stats.classifier_test(*(lambda r, t: (r.z, t.z))(
        *make_mock_pair("none", 0.0, seed=s)), seed=s)["p_value"] < 0.05
        for s in range(40)]
    assert np.mean(hits) <= 0.2


def test_ks_test_is_bonferroni_corrected():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 4)), rng.normal(size=(200, 4))
    y[:, 2] += 1.0
    out = stats.ks_test(x, y)
    assert out["per_dim_p"].argmin() == 2
    assert out["p_value"] == min(1.0, out["per_dim_p"].min() * 4)
    assert out["p_value"] < 0.01


def test_bbsd_quiet_without_shift_loud_with_label_shift():
    r, t = make_mock_pair("none", 0.0, seed=6)
    assert stats.bbsd_test(r.probs, t.probs)["p_value"] > 0.01
    r, t = make_mock_pair("label", 1.0, seed=6)
    assert stats.bbsd_test(r.probs, t.probs)["p_value"] < 0.01


def test_total_variation():
    assert stats.total_variation([0.5, 0.5, 0.0], [0.5, 0.5, 0.0]) == 0.0
    assert stats.total_variation([1, 0, 0], [0, 0, 1]) == 1.0
    assert abs(stats.total_variation([0.36, 0.36, 0.28], [0.05, 0.15, 0.80]) - 0.52) < 1e-9


def test_importance_resample_follows_weights():
    w = np.array([1.0, 3.0])
    idx = stats.importance_resample(20000, w, seed=0)
    assert abs((idx == 1).mean() - 0.75) < 0.02
    assert np.array_equal(idx, stats.importance_resample(20000, w, seed=0))
