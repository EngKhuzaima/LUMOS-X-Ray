# Tests for shifts_label.py. Owner: Khuzaima (B).
import numpy as np
import pandas as pd

from lumos_shift.contracts import MANIFEST_COLUMNS, NPZ_KEYS
from lumos_shift.data import dxa_columns
from lumos_shift.mock import make_mock_pair
from lumos_shift.shifts_label import (
    build_concept_manifests,
    build_label_manifests,
    class_probs,
    draw_batch,
    relabel_concept,
    resample_class_mix,
    verify_concept_shift,
    verify_label_shift,
)


def _mock_target_df(n=90):
    rng = np.random.default_rng(1)
    t_vals = rng.normal(-1.5, 1.0, n)
    labels = np.where(t_vals <= -2.5, 2, np.where(t_vals < -1.0, 1, 0))
    df = pd.DataFrame({
        "patient_id": np.arange(1001, 1001 + n),
        "image_path": [f"images/{1001 + i}_1.png" for i in range(n)],
        "view": ["AP"] * n,
        "label": labels,
        "split_role": ["ood_test"] * n,
    })
    meta = pd.DataFrame({
        "patient_id": df["patient_id"],
        "label": labels,
        "t_value": t_vals,
        "bmd": rng.uniform(0.5, 1.2, n),
    })
    return df, meta


def test_resample_class_mix_hits_target_mix(cfg):
    labels = np.array([0] * 30 + [1] * 30 + [2] * 30)
    for sev, mix in zip(["mild", "medium", "strong"], cfg["shifts"]["label"]["mix"]):
        idx = resample_class_mix(labels, mix, n=200, seed=cfg["seed"])
        assert len(idx) == 200
        got = class_probs(labels[idx])
        assert np.allclose(got, mix, atol=0.015), f"{sev}: got {got}, expected {mix}"


def test_draw_batch_works_on_batch_and_dataframe(cfg):
    _, tgt = make_mock_pair("none", 0.0, n_tgt=80, seed=0)
    b = draw_batch(tgt, "strong", n=100, seed=42, cfg=cfg)
    assert len(b) == 100
    assert np.allclose(class_probs(b.y), [0.05, 0.15, 0.80], atol=0.02)

    df, _ = _mock_target_df(80)
    bdf = draw_batch(df, "medium", n=100, seed=42, cfg=cfg)
    assert len(bdf) == 100
    assert np.allclose(class_probs(bdf["label"]), [0.15, 0.25, 0.60], atol=0.02)


def test_label_manifests_keep_patients_disjoint_and_contract(tmp_path, cfg):
    df, _ = _mock_target_df(90)
    ref_pids = set(range(1, 401))
    written = build_label_manifests(df, tmp_path, cfg=cfg, n=100, seed=cfg["seed"])
    assert set(written) == {"mild", "medium", "strong"}
    for sev, path in written.items():
        m = pd.read_csv(path)
        assert tuple(m.columns) == MANIFEST_COLUMNS
        assert (m["family"] == "label").all()
        assert (m["severity"] == sev).all()
        assert set(m["patient_id"]).isdisjoint(ref_pids)
        assert not dxa_columns(m)


def test_concept_relabel_and_no_dxa_leakage(tmp_path, cfg):
    df, meta = _mock_target_df(90)
    _, default_info = relabel_concept(df, meta, cutoff=-2.5)
    assert default_info["n_mismatch_default"] == 0

    written, infos = build_concept_manifests(df, meta, tmp_path, cfg=cfg)
    assert set(written) == {"mild", "medium", "strong"}
    prev_osteo = (df["label"] == 2).mean()
    for sev, info in zip(["mild", "medium", "strong"], infos):
        m = pd.read_csv(written[sev])
        assert tuple(m.columns) == MANIFEST_COLUMNS
        assert (m["family"] == "concept").all()
        assert list(m["image_path"]) == list(df["image_path"])
        assert not dxa_columns(m)
        osteo_share = (m["label"] == 2).mean()
        assert osteo_share >= prev_osteo
        prev_osteo = osteo_share
        assert info["pct_changed"] > 0

    # Also verify contract NPZ files cannot carry DXA keys
    npz_path = tmp_path / "sample.npz"
    np.savez(
        npz_path,
        z=np.zeros((4, 8), dtype=np.float32),
        probs=np.full((4, 3), 1 / 3, dtype=np.float32),
        y=np.array([0, 1, 2, 0]),
        patient_id=np.array([1, 2, 3, 4]),
        image_id=np.array(["1_1", "2_1", "3_1", "4_1"], dtype=str),
    )
    d = np.load(npz_path, allow_pickle=False)
    assert tuple(d.files) == NPZ_KEYS
    assert not dxa_columns(pd.DataFrame(columns=d.files))


def test_verification_rows_on_mock(cfg):
    ref, ood = make_mock_pair("none", 0.0, n_ref=120, n_tgt=90, seed=3)
    shifted = draw_batch(ood, "strong", n=120, seed=42, cfg=cfg)
    row_l = verify_label_shift(ref.y, ref, ood, shifted, "strong", n_perm=50, seed=42)
    assert row_l["tv_from_train"] > 0.3
    assert row_l["sampled_with_replacement"] is True

    new_y = np.where(ood.y == 1, 2, ood.y)
    row_c = verify_concept_shift(ref, ood, new_y, {"cutoff": -1.5, "pct_changed": 30.0, "n_mismatch_default": 0}, n_perm=50)
    assert row_c["mmd_p"] > 0.01
