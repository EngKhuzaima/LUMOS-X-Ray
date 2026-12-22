"""Batch-size curves: run on mock data, no model or GPU needed."""
import pandas as pd
import pytest

from lumos_shift.batch_size_curves import DETECTORS, Case, plot_family, run_curves
from lumos_shift.mock import make_mock_pair


def _case(family, severity="strong"):
    ref, _ = make_mock_pair("none", n_ref=150, seed=0)
    draw = lambda n, rng: make_mock_pair(family, 1.0, n_ref=10, n_tgt=n,
                                         seed=int(rng.integers(1e9)))[1]
    return Case(family, severity, ref, draw)


def test_bigger_batches_find_more_label_shift_and_the_plot_is_written(tmp_path):
    df = run_curves([_case("label"), _case("none")], [10, 80], n_batches=12, n_perm=60)
    assert set(df.detector) == set(DETECTORS) and len(df) == 2 * 2 * len(DETECTORS)
    rate = df.set_index(["family", "detector", "batch_size"]).detection_rate
    assert rate["label", "MMD", 80] > 0.8
    assert rate["label", "BBSE", 80] >= rate["label", "BBSE", 10]
    assert rate["none", "MMD", 80] < 0.35
    pytest.importorskip("matplotlib")
    assert plot_family(df, "label", tmp_path / "p.png").stat().st_size > 5000


def test_heldout_patients_are_refused():
    case = _case("none")
    case.reference.meta["pool"] = "heldout"
    with pytest.raises(PermissionError):
        run_curves([case], [10], n_batches=1)


def test_plot_accepts_a_table_with_one_shared_no_shift_case(tmp_path):
    pytest.importorskip("matplotlib")
    df = pd.DataFrame([dict(detector="BBSD", family=f, severity=s, batch_size=n,
                            detection_rate=0.5, detection_std=0.1)
                       for f, s in (("none", "none"), ("concept", "mild")) for n in (10, 20)])
    assert plot_family(df, "concept", tmp_path / "c.png").exists()
