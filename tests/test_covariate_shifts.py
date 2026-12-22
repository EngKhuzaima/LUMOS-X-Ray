import numpy as np

from lumos_shift.shifts_covariate import acquisition


def fake_xray():
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(0.5, 0.15, (224, 180)), 0, 1).astype(np.float32)


def test_acquisition_stays_in_range():
    for level in range(3):
        out = acquisition(fake_xray(), level, seed=1)
        assert out.shape == (224, 180)
        assert out.min() >= 0 and out.max() <= 1


def test_stronger_level_changes_more():
    img = fake_xray()
    diffs = [np.abs(acquisition(img, l, seed=1) - img).mean() for l in range(3)]
    assert diffs[0] < diffs[1] < diffs[2]


def test_same_seed_same_image():
    img = fake_xray()
    assert np.array_equal(acquisition(img, 1, seed=7), acquisition(img, 1, seed=7))


def test_view_mix_fraction():
    import pandas as pd
    from lumos_shift.shifts_covariate import view_mix
    ap = pd.DataFrame({"patient_id": range(50), "view": "AP"})
    lat = pd.DataFrame({"patient_id": range(50), "view": "lateral"})
    for frac in [0.25, 0.5, 1.0]:
        b = view_mix(ap, lat, frac, n=40, seed=0)
        assert len(b) == 40
        assert (b.view == "lateral").sum() == round(40 * frac)
