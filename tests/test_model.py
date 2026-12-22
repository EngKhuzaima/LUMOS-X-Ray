# Tests for model.py. Owner: Khuzaima (B).
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lumos_shift.model import load_image_table, train


def _require_torch():
    try:
        import torch
        import torchvision  # noqa: F401
        torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=1e-3)
    except (ImportError, OSError) as exc:
        pytest.skip(f"torch unavailable in this environment: {exc}")


def _make_mock_dataset(root, n_per_role=6):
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
                    img_rows.append({
                        "patient_id": pid,
                        "image_index": idx,
                        "image_path": f"images/{name}",
                    })
                pid += 1
    pools_csv = root / "pools.csv"
    pd.DataFrame(pools_rows).to_csv(pools_csv, index=False)
    pd.DataFrame(img_rows).to_csv(root / "images.csv", index=False)
    return pools_csv, root


def test_load_image_table_excludes_heldout_and_lateral(tmp_path):
    pools_csv, root = _make_mock_dataset(tmp_path, n_per_role=3)
    df = pd.read_csv(pools_csv)
    df.loc[0, "pool"] = "heldout"
    df.loc[0, "role"] = "heldout"
    df.to_csv(pools_csv, index=False)

    ap = load_image_table(pools_csv, root, view="AP", allow_heldout=False)
    assert (ap["view"] == "AP").all()
    assert "heldout" not in set(ap["pool"])
    assert df.loc[0, "patient_id"] not in set(ap["patient_id"])


def test_train_one_epoch_on_mock_images(tmp_path, cfg):
    _require_torch()
    pools_csv, root = _make_mock_dataset(tmp_path, n_per_role=6)
    cfg = {**cfg, "model": {**cfg["model"], "epochs": 1, "batch_size": 4, "image_size": 64}}
    out_path = tmp_path / "artifacts" / "model.pt"

    res = train(cfg, str(pools_csv), str(root), str(out_path), pretrained=False)
    assert out_path.exists()
    assert len(res["history"]) == 1
    assert res["best_epoch"] == 1
    assert 0.0 <= res["id_val"]["accuracy"] <= 1.0
    assert 0.0 <= res["id_test"]["macro_f1"] <= 1.0
    assert np.asarray(res["id_test"]["confusion_matrix"]).shape == (3, 3)
