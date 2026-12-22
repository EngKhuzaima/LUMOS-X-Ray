import numpy as np
import pandas as pd

from lumos_shift import split_manifests as sm
from lumos_shift.config import load_config
from lumos_shift.contracts import MANIFEST_COLUMNS


def _fake_table():
    roles = ["train"] * 30 + ["id_val"] * 10 + ["id_test"] * 10 + ["ood_val"] * 10 + ["ood_test"] * 20
    pools = pd.DataFrame({"patient_id": range(1, len(roles) + 1), "label": np.arange(len(roles)) % 3,
                          "pool": ["reference" if r in sm.ID_ROLES else "target" for r in roles],
                          "role": roles})
    images = pd.DataFrame([(p, k, f"images/{p:03d}_{k}.png") for p in pools.patient_id for k in (1, 2)],
                          columns=["patient_id", "image_index", "image_path"])
    return sm.image_table(images, pools)


def test_id_part_is_never_shifted():
    t = _fake_table()
    for fn in [sm.acquisition_manifests, sm.view_manifests]:
        for df in fn(t).values():
            assert list(df.columns) == list(MANIFEST_COLUMNS)
            ident = df[df.split_role.isin(sm.ID_ROLES)]
            assert (ident.view == "AP").all() and (ident.params == "{}").all()


def test_view_lateral_share_follows_severity():
    t = _fake_table()
    shares = [(df[df.split_role.isin(sm.OOD_ROLES)].view == "lateral").mean()
              for df in sm.view_manifests(t).values()]
    assert shares[0] < shares[1] < shares[2] == 1.0


def test_label_mix_moves_towards_osteoporosis():
    t = _fake_table()
    out = sm.label_manifests(t, cfg=load_config())
    p_strong = (out["strong"].query("split_role == 'ood_test'").label == 2).mean()
    assert p_strong > 0.6
