# Tests for tests_spurious.py (mock data only). Owner: Ammar (C).
import numpy as np

from lumos_shift.contracts import Batch, validate_test_output
from lumos_shift.mock import make_mock_pair
from lumos_shift.tests_spurious import OccBatch, region_name, test_spurious

RUNS = 30


def _p(family, severity):
    return np.array([test_spurious(*make_mock_pair(family, severity, n_ref=160, seed=s),
                                   n_perm=199)["p_value"] for s in range(RUNS)])


def test_catches_a_broken_shortcut_and_names_the_corner():
    outs = [validate_test_output(test_spurious(*make_mock_pair("spurious", 0.9, n_ref=160, seed=s),
                                               n_perm=199)) for s in range(RUNS)]
    assert np.mean([o["p_value"] < 0.05 for o in outs]) > 0.8
    assert np.mean([o["attributes"] == ["top-left corner"] for o in outs]) > 0.8


def test_stays_quiet_on_no_shift_covariate_and_concept():
    for family, severity in [("none", 0.0), ("covariate", 1.0), ("concept", 1.0)]:
        assert (_p(family, severity) < 0.05).mean() <= 0.2, family


def test_label_shift_rarely_looks_like_a_shortcut():
    assert (_p("label", 1.0) < 0.0125).mean() <= 0.2


def test_does_not_use_target_labels():
    r, t = make_mock_pair("spurious", 0.9, n_ref=160, seed=1)
    with_y = test_spurious(r, t, n_perm=99)
    t.y = None
    assert test_spurious(r, t, n_perm=99) == with_y


def test_without_occlusion_outputs_it_says_nothing():
    r, t = make_mock_pair("spurious", 0.9, seed=1)
    out = test_spurious(Batch(r.z, r.probs, r.y), t)
    assert out["p_value"] == 1.0 and out["skipped"]


def test_subset_keeps_the_hidden_region_outputs():
    r, _ = make_mock_pair("none", 0.0, n_ref=20, seed=1)
    s = r.subset([3, 1])
    assert isinstance(s, OccBatch) and np.array_equal(s.occ, r.occ[[3, 1]])


def test_region_names():
    assert region_name(0, 49) == "top-left corner"
    assert region_name(48, 49) == "bottom-right corner"
    assert region_name(24, 49) == "region row 4, column 4 of 7x7"
