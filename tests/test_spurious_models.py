# Tests for spurious_models.py. Owner: Ammar (C).
import json

import numpy as np
import pandas as pd
import pytest

from lumos_shift.contracts import MANIFEST_COLUMNS, Batch
from lumos_shift.model import load_image_table
from lumos_shift.shifts_spurious import marker_agreement
from lumos_shift.spurious_models import (_marker_loader, assign_role_markers, build_manifest,
                                         compose_batch, load_outputs, occlude, run_all)
from tests.test_model import _make_mock_dataset, _require_torch


def _table(n=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for pool, roles in [("reference", ["train", "id_val", "id_test"]),
                        ("target", ["ood_val", "ood_test"])]:
        for role in roles:
            rows += [{"pool": pool, "role": role, "label": int(y)} for y in rng.integers(0, 3, n)]
    df = pd.DataFrame(rows)
    df["patient_id"] = np.arange(1, len(df) + 1)
    df["image_path"] = [f"/somewhere/images/{p:03d}_1.png" for p in df.patient_id]
    df["view"] = "AP"
    return df


@pytest.mark.parametrize("q", [0.6, 0.8, 0.95])
def test_reference_follows_the_shortcut_and_target_does_not(q):
    df = assign_role_markers(_table(), q, seed=42)
    rate = df.loc[df.role == "train", "marker"].mean()
    for role in ("train", "id_val", "id_test"):
        s = df[df.role == role]
        assert marker_agreement(s.label, s.marker) == pytest.approx(q, abs=1 / len(s))
    for role in ("ood_val", "ood_test"):
        s = df[df.role == role]
        assert s.marker.mean() == pytest.approx(rate, abs=1 / len(s))
        assert abs(s.marker.astype(float).corr((s.label == 2).astype(float))) < 0.2


def test_manifest_keeps_the_contract():
    m = build_manifest(assign_role_markers(_table(20), 0.8, 42), 0.8, "medium", 42, 16)
    assert list(m.columns) == list(MANIFEST_COLUMNS)
    assert set(m.split_role) == {"train", "id_val", "id_test", "ood_val", "ood_test"}
    assert m.image_path.iloc[0] == "images/001_1.png"
    assert json.loads(m.params.iloc[0])["q"] == 0.8


def test_compose_batch_picks_the_right_output():
    n = 4
    b0 = Batch(z=np.zeros((n, 2)), probs=np.tile([1, 0, 0], (n, 1)), y=np.arange(n) % 3,
               patient_id=np.arange(n))
    b1 = Batch(z=np.ones((n, 2)), probs=np.tile([0, 0, 1], (n, 1)), y=b0.y,
               patient_id=b0.patient_id)
    out = compose_batch(b0, b1, [3, 1, 0], [True, False, True])
    assert out.z[:, 0].tolist() == [1, 0, 1]
    assert out.pred.tolist() == [2, 0, 2]
    assert out.patient_id.tolist() == [3, 1, 0]


def test_loader_draws_marker_only_in_the_corner_even_when_training(tmp_path, cfg):
    _require_torch()
    import torch
    pools, root = _make_mock_dataset(tmp_path, n_per_role=3)
    df = load_image_table(pools, root, view="AP")
    small = {**cfg, "model": {**cfg["model"], "image_size": 64, "rotation_deg": 0}}
    get = lambda on, train: next(iter(_marker_loader(df, np.full(len(df), on), small, train)))
    diff = (get(True, False)[0] - get(False, False)[0]).abs()
    assert diff[..., 16:, :].max() == 0 and diff[..., :, 16:].max() == 0
    assert diff[..., :16, :16].max() > 0
    # with rotation on, the marker is still an exact white square
    small["model"]["rotation_deg"] = 5
    x = get(True, True)[0]
    assert torch.all(x[:, 0, :16, :16] == x[0, 0, 0, 0])


def test_occlude_changes_one_cell():
    torch = pytest.importorskip("torch")
    x = torch.rand(2, 3, 224, 224)
    diff = (occlude(x, 0) - x).abs()
    assert diff[..., :32, :32].max() > 0
    assert diff[..., 32:, :].max() == 0 and diff[..., :, 32:].max() == 0


def test_run_all_end_to_end_on_mock_images(tmp_path, cfg):
    _require_torch()
    pools, root = _make_mock_dataset(tmp_path / "data", n_per_role=6)
    p = pd.read_csv(pools)
    p.loc[p.role == "ood_val", "role"] = "ood_test"
    p.loc[p.index[-1], ["pool", "role"]] = "heldout"
    p.to_csv(pools, index=False)
    small = {**cfg, "model": {**cfg["model"], "epochs": 1, "batch_size": 4, "image_size": 64}}
    res = run_all(small, pools, root, tmp_path / "out", pretrained=False)
    assert res.q.tolist() == [0.6, 0.8, 0.95]
    assert np.isfinite(res.drop(columns="severity").to_numpy(dtype=float)).all()

    m0, m1, table = load_outputs(tmp_path / "out", 0.95, "target")
    assert len(m0) == len(m1) == len(table) == 5
    assert p.patient_id.iloc[-1] not in set(table.patient_id)        # held-out stays out
    occ = np.load(tmp_path / "out" / "q95_target_occ.npz")
    assert occ["m0"].shape == (5, 49, 3)
    assert not np.allclose(m0.z, m1.z)
