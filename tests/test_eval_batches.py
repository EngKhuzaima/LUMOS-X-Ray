import pandas as pd

from lumos_shift.eval_batches import build_all


def test_eval_batches_only_use_heldout(tmp_path, fake_meta):
    pools = pd.DataFrame({"patient_id": fake_meta.patient_id,
                          "pool": ["heldout" if i % 5 == 0 else "reference" for i in range(len(fake_meta))]})
    rows = [{"patient_id": p, "image_path": f"{p}_{k}.png", "view": v, "label": l}
            for p, l in zip(fake_meta.patient_id, fake_meta.label) for k, v in [(1, "AP"), (2, "lateral")]]
    idx = build_all(pd.DataFrame(rows), pools, fake_meta, tmp_path)
    assert len(idx) == 55   # none x5 + 5 families x 2 severities x 5 draws
    held = set(pools.loc[pools.pool == "heldout", "patient_id"])
    for f in idx.file:
        assert set(pd.read_csv(tmp_path / f).patient_id) <= held
