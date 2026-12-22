# Tests for embed.py. Owner: Khuzaima (B).
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lumos_shift.contracts import NPZ_KEYS, Batch
from lumos_shift.embed import extract_pools
from lumos_shift.model import train


def _require_torch():
    try:
        import torch
        import torchvision  # noqa: F401
        torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=1e-3)
    except (ImportError, OSError) as exc:
        pytest.skip(f"torch unavailable in this environment: {exc}")


def _make_mock_dataset(root, n_per_role=4):
    img_dir = root / "images"
    img_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    pools_rows, img_rows = [], []
    pid = 1
    for pool, roles in [("reference", ["train", "id_val", "id_test"]), ("target", ["ood_val"])]:
        for role in roles:
            for k in range(n_per_role):
                label = k % 3
                pools_rows.append({"patient_id": pid, "label": label, "pool": pool, "role": role})
                for idx in (1, 2):
                    arr = rng.integers(0, 255, (64, 64), dtype=np.uint8)
                    name = f"{pid:03d}_{idx}.png"
                    Image.fromarray(arr).save(img_dir / name)
                    img_rows.append({"patient_id": pid, "image_index": idx, "image_path": f"images/{name}"})
                pid += 1
    pools_csv = root / "pools.csv"
    pd.DataFrame(pools_rows).to_csv(pools_csv, index=False)
    pd.DataFrame(img_rows).to_csv(root / "images.csv", index=False)
    return pools_csv, root


def _train_mock_model(tmp_path, cfg):
    _require_torch()
    pools_csv, root = _make_mock_dataset(tmp_path / "data", n_per_role=4)
    df = pd.read_csv(pools_csv)
    df.loc[df.index[-1], ["pool", "role"]] = ["heldout", "heldout"]
    df.to_csv(pools_csv, index=False)
    local_cfg = {**cfg, "model": {**cfg["model"], "epochs": 1, "batch_size": 4, "image_size": 64}}
    model_path = tmp_path / "artifacts" / "model.pt"
    train(local_cfg, str(pools_csv), str(root), str(model_path), pretrained=False)
    return local_cfg, model_path, pools_csv, root


def test_extract_pools_contract_and_determinism(tmp_path, cfg):
    local_cfg, model_path, pools_csv, root = _train_mock_model(tmp_path, cfg)
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"

    written = extract_pools(local_cfg, model_path, pools_csv, root, out1, pool="all")
    assert set(written) == {"reference", "target"}
    assert not (out1 / "heldout.npz").exists()

    for name in ("reference", "target"):
        d = np.load(out1 / f"{name}.npz", allow_pickle=False)
        assert tuple(d.files) == NPZ_KEYS
        n = len(d["y"])
        assert d["z"].shape == (n, 512)
        assert d["probs"].shape == (n, 3)
        assert np.allclose(d["probs"].sum(axis=1), 1.0, atol=1e-5)

        meta = pd.read_csv(out1 / f"{name}_manifest.csv")
        assert list(d["patient_id"]) == list(meta["patient_id"])
        assert list(d["image_id"]) == list(meta["image_id"])
        assert set(meta["view"]) == {"AP", "lateral"}

        batch = Batch.from_npz(out1 / f"{name}.npz")
        assert len(batch) == n

    extract_pools(local_cfg, model_path, pools_csv, root, out2, pool="all")
    d1 = np.load(out1 / "reference.npz", allow_pickle=False)
    d2 = np.load(out2 / "reference.npz", allow_pickle=False)
    assert np.allclose(d1["z"], d2["z"])
    assert np.allclose(d1["probs"], d2["probs"])


def test_heldout_refused_by_default(tmp_path, cfg):
    pools_csv, root = _make_mock_dataset(tmp_path / "data", n_per_role=2)
    out = tmp_path / "out_locked"
    with pytest.raises(PermissionError):
        extract_pools(cfg, tmp_path / "missing.pt", pools_csv, root, out, pool="heldout")
    assert not (out / "heldout.npz").exists()


def test_heldout_allowed_when_configured(tmp_path, cfg):
    local_cfg, model_path, pools_csv, root = _train_mock_model(tmp_path, cfg)
    out = tmp_path / "out_unlocked"
    unlocked = {**local_cfg, "split": {**local_cfg["split"], "allow_heldout": True}}
    written = extract_pools(unlocked, model_path, pools_csv, root, out, pool="heldout")
    assert "heldout" in written and (out / "heldout.npz").exists()
