import numpy as np
import pytest

from lumos_shift.mock import REF_PRIOR
from lumos_shift.shifts_spurious import (CORNERS, add_marker, assign_markers,
                                         marker_agreement)


def _labels(n, seed=0):
    return np.random.default_rng(seed).choice(3, size=n, p=REF_PRIOR)


# ------------------------------------------------------------------ add_marker
@pytest.mark.parametrize("corner", CORNERS)
def test_add_marker_paints_only_the_corner_square(corner):
    img = np.full((64, 48), 0.3, dtype=np.float32)
    out = add_marker(img, size=16, corner=corner)
    rows = slice(0, 16) if corner.startswith("top") else slice(48, 64)
    cols = slice(0, 16) if corner.endswith("left") else slice(32, 48)
    assert np.all(out[rows, cols] == 1.0)
    out[rows, cols] = 0.3
    assert np.all(out == 0.3)          # nothing else changed
    assert np.all(img == 0.3)          # input left untouched


def test_add_marker_uint8_and_channels():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    out = add_marker(img, size=8)
    assert out.dtype == np.uint8
    assert np.all(out[:8, :8] == 255) and out[8:, :].max() == 0


def test_add_marker_rejects_bad_arguments():
    img = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        add_marker(img, size=11)
    with pytest.raises(ValueError):
        add_marker(img, corner="middle")


# -------------------------------------------------------------- assign_markers
@pytest.mark.parametrize("q", [0.6, 0.8, 0.95])
def test_training_marker_agrees_with_osteoporosis_exactly_q(q):
    y = _labels(400)
    m = assign_markers(y, q, seed=42)
    assert m.dtype == bool and m.shape == y.shape
    assert abs(marker_agreement(y, m) - q) <= 1 / len(y)


def test_assignment_is_reproducible_from_the_seed():
    y = _labels(300)
    assert np.array_equal(assign_markers(y, 0.8, seed=1),
                          assign_markers(y, 0.8, seed=1))
    assert not np.array_equal(assign_markers(y, 0.8, seed=1),
                              assign_markers(y, 0.8, seed=2))


def test_target_keeps_marker_rate_but_breaks_the_link():
    y_ref, y_tgt = _labels(2000, seed=0), _labels(2000, seed=1)
    m_ref = assign_markers(y_ref, 0.95, seed=0)
    rate = m_ref.mean()
    m_tgt = assign_markers(y_tgt, 0.95, seed=0, keep_rate=rate)

    assert abs(m_tgt.mean() - rate) <= 1 / len(y_tgt)       # same marker rate
    p2 = (y_tgt == 2).mean()
    chance = rate * p2 + (1 - rate) * (1 - p2)               # independent marker
    assert abs(marker_agreement(y_tgt, m_tgt) - chance) < 0.04
    assert marker_agreement(y_ref, m_ref) > 0.94             # shortcut in training


def test_assign_markers_rejects_bad_arguments():
    y = _labels(50)
    with pytest.raises(ValueError):
        assign_markers(y, 1.2, seed=0)
    with pytest.raises(ValueError):
        assign_markers(y, 0.8, seed=0, keep_rate=-0.1)
