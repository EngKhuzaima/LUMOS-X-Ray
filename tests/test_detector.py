import warnings

from lumos_shift.detector import detect
from lumos_shift.mock import make_mock_pair
from lumos_shift.shifts_label import who_label


def test_detect_runs_and_keeps_contract_with_dummy_tests():
    r, t = make_mock_pair("covariate", 1.0, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = detect(r, t)
    assert out["shift_type"] in {"none", "covariate", "label", "concept", "spurious", "mixed"}
    assert set(out["tests"]) == {"covariate", "label", "concept", "spurious"}


def test_mock_families_all_build():
    for fam in ["none", "covariate", "label", "concept", "spurious"]:
        r, t = make_mock_pair(fam, 0.8, seed=5)
        assert r.y is not None and len(t) == 100


def test_who_label_rule():
    assert list(who_label([-3.0, -2.5, -2.4, -1.0, -0.9])) == [2, 2, 1, 0, 0]
