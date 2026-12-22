import numpy as np

from lumos_shift.contracts import Batch
from lumos_shift.mock import make_mock_pair
from lumos_shift.shifts_covariate import acquisition
from lumos_shift.tests_covariate import test_covariate as tcov


def test_tcov_quiet_without_shift():
    ref, tgt = make_mock_pair("none", 0.0, seed=3)
    assert tcov(ref, tgt)["p_value"] > 0.01


def test_tcov_fires_on_covariate():
    ref, tgt = make_mock_pair("covariate", 1.0, seed=3)
    assert tcov(ref, tgt)["p_value"] < 0.01


def test_tcov_names_the_image_change():
    rng = np.random.default_rng(0)
    imgs = np.clip(rng.normal(0.5, 0.15, (60, 64, 64)), 0, 1).astype(np.float32)
    ref, tgt = make_mock_pair("none", 0.0, n_ref=60, n_tgt=60, seed=1)
    ref.images = imgs[:30]
    tgt.images = np.stack([acquisition(im, 2, seed=i) for i, im in enumerate(imgs[30:])])
    ref = Batch(ref.z[:30], ref.probs[:30], images=ref.images)
    tgt = Batch(tgt.z[:30], tgt.probs[:30], images=tgt.images)
    out = tcov(ref, tgt)
    assert out["p_value"] < 0.05
    assert "brightness" in out["attributes"]
