# Tests for tests_label.py. Owner: Khuzaima (B).
import warnings

import numpy as np
import pandas as pd
import pytest

from lumos_shift.contracts import validate_test_output
from lumos_shift.detector import detect
from lumos_shift.mock import make_mock_pair
from lumos_shift.tests_label import (
    plot_baseline_curves,
    plot_exam_summary,
    run_label_concept_baselines,
    summarize_exam_results,
    test_concept,
    test_label,
)


def test_label_fires_on_label_shift_and_clears_covariate():
    ref, tgt = make_mock_pair("label", 1.0, n_ref=300, n_tgt=120, seed=4)
    out = validate_test_output(test_label(ref, tgt, n_null=150, n_perm=150, seed=4))
    assert out["p_value"] < 0.05
    assert out["covariate_remains"] is False
    assert "label_prior" in out["attributes"]
    assert out["condition_number"] > 0
    assert abs(out["target_mix"][2] - 0.80) < 0.15


def test_label_false_positive_rate_near_five_percent():
    hits = []
    for s in range(40):
        ref, tgt = make_mock_pair("none", 0.0, n_ref=300, n_tgt=100, seed=s)
        out = test_label(ref, tgt, n_null=100, n_perm=30, seed=s)
        hits.append(out["p_value"] < 0.05)
    fpr = float(np.mean(hits))
    assert fpr <= 0.15, f"unexpectedly high FPR {fpr}"


def test_label_disambiguates_covariate_only_shift():
    ref, tgt = make_mock_pair("covariate", 1.0, n_ref=300, n_tgt=120, seed=7)
    out = validate_test_output(test_label(ref, tgt, n_null=100, n_perm=150, seed=7))
    assert out["covariate_remains"] is True
    assert "covariate_remains" in out["attributes"]


def test_label_high_dim_small_n_no_shift_mmd_quiet():
    from lumos_shift.contracts import Batch

    rng = np.random.default_rng(123)
    z_r = rng.normal(size=(80, 512))
    z_t = rng.normal(size=(80, 512))
    p_r = np.full((80, 3), 1 / 3)
    p_t = np.full((80, 3), 1 / 3)
    y_r = np.arange(80) % 3
    ref = Batch(z=z_r, probs=p_r, y=y_r)
    tgt = Batch(z=z_t, probs=p_t)
    out = test_label(ref, tgt, n_null=50, n_perm=100, seed=42)
    assert out["mmd_after_p"] > 0.05
    assert out["covariate_remains"] is False


def test_concept_without_labels_returns_one():
    ref, tgt = make_mock_pair("concept", 0.8, seed=2)
    out = validate_test_output(test_concept(ref, tgt, labelled_target=None))
    assert out["p_value"] == 1.0
    assert out["statistic"] is None
    assert out["attributes"] == ["concept shift cannot be ruled out without labels"]


def test_concept_fires_on_concept_shift_and_quiet_on_none_and_label():
    ref, tgt_c = make_mock_pair("concept", 0.8, n_ref=300, n_tgt=200, seed=5)
    out_c = validate_test_output(test_concept(ref, tgt_c, labelled_target=tgt_c))
    assert out_c["p_value"] < 0.01
    assert out_c["statistic"] > 0.1

    ref0, tgt0 = make_mock_pair("none", 0.0, n_ref=300, n_tgt=200, seed=1)
    out0 = validate_test_output(test_concept(ref0, tgt0, labelled_target=tgt0))
    assert out0["p_value"] > 0.05

    refl, tgtl = make_mock_pair("label", 1.0, n_ref=300, n_tgt=200, seed=1)
    outl = validate_test_output(test_concept(refl, tgtl, labelled_target=tgtl))
    assert outl["p_value"] > 0.05

    none_hits = [
        test_concept(*make_mock_pair("none", 0.0, n_ref=300, n_tgt=200, seed=s),
                     labelled_target=make_mock_pair("none", 0.0, n_ref=300, n_tgt=200, seed=s)[1])["p_value"] < 0.0125
        for s in range(30)
    ]
    assert np.mean(none_hits) <= 0.15


def test_detector_uses_label_and_concept_tests():
    ref, tgt_c = make_mock_pair("concept", 0.8, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out_unlab = detect(ref, tgt_c)
        out_lab = detect(ref, tgt_c, labelled_target=tgt_c)
    assert out_unlab["tests"]["concept"]["p_value"] == 1.0
    assert out_lab["shift_type"] == "concept"


def test_baselines_bbsd_and_bbse_detect_label_not_pure_concept(tmp_path):
    id_val, id_test = make_mock_pair("none", 0.0, n_ref=400, n_tgt=400, seed=10)
    _, ood_test = make_mock_pair("none", 0.0, n_ref=100, n_tgt=400, seed=11)

    df = run_label_concept_baselines(
        id_val, id_test, ood_test,
        batch_sizes=(20, 100), n_batches=25, n_null=80, seed=42,
    )
    assert set(df["detector"]) == {"BBSD", "BBSE"}
    assert set(df["batch_size"]) == {20, 100}

    # Both BBSD and BBSE detect strong label shift at n=100, while staying near FPR on pure concept
    sub100 = df[df["batch_size"] == 100]
    for det in ("BBSD", "BBSE"):
        rate_lbl = float(sub100[(sub100.detector == det) & (sub100.family == "label") & (sub100.severity == "strong")]["detection_rate"].iloc[0])
        rate_con = float(sub100[(sub100.detector == det) & (sub100.family == "concept") & (sub100.severity == "strong")]["detection_rate"].iloc[0])
        rate_none = float(sub100[(sub100.detector == det) & (sub100.family == "none")]["detection_rate"].iloc[0])
        assert rate_lbl > 0.7
        assert rate_con <= 0.2
        assert rate_none <= 0.2

    # Refuses heldout batches
    held = id_val.subset(np.arange(20))
    held.meta["pool"] = "heldout"
    with pytest.raises(PermissionError):
        run_label_concept_baselines(held, id_test, ood_test, batch_sizes=(20,), n_batches=5)

    pytest.importorskip("matplotlib")
    out_png = plot_baseline_curves(df, tmp_path / "baselines.png")
    assert out_png.exists() and out_png.stat().st_size > 0


def test_summarize_exam_results_and_plot(tmp_path):
    rows = []
    for d in range(5):
        rows.append({"family": "none", "severity": "none", "draw": d, "true_type": "none",
                     "pred_type": "none", "score": 0.1 + 0.02 * d, "pred_severity": 0.0,
                     "true_severity_num": 0.0, "acc_drop": 0.01 * d})
        for sev, s_num, sc, drop in [("mild", 0.5, 0.7 + 0.02 * d, 0.05),
                                     ("strong", 1.0, 0.95 + 0.005 * d, 0.12)]:
            rows.append({"family": "label", "severity": sev, "draw": d, "true_type": "label",
                         "pred_type": "label", "score": sc, "pred_severity": s_num * 0.9,
                         "true_severity_num": s_num, "acc_drop": drop})
            rows.append({"family": "concept", "severity": sev, "draw": d, "true_type": "concept",
                         "pred_type": "concept" if sev == "strong" else "none",
                         "score": sc - 0.35, "pred_severity": s_num * 0.4,
                         "true_severity_num": s_num, "acc_drop": drop + 0.04})

    res = summarize_exam_results(pd.DataFrame(rows), out_dir=tmp_path)
    assert len(res["per_draw"]) == 10
    assert set(res["summary"]["family"]) == {"label", "concept"}
    assert (tmp_path / "per_draw_label_concept.csv").exists()
    assert (tmp_path / "summary_label_concept.csv").exists()
    assert (tmp_path / "confusion_label_concept.csv").exists()

    pytest.importorskip("matplotlib")
    out_png = plot_exam_summary(pd.DataFrame(rows), tmp_path / "exam.png")
    assert out_png.exists() and out_png.stat().st_size > 0
