import numpy as np
import pandas as pd
import pytest

from lumos_shift.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def fake_meta():
    """803 fake patients with the real LUMOS class counts + fake DXA columns."""
    rng = np.random.default_rng(0)
    labels = np.r_[np.zeros(289), np.ones(291), np.full(223, 2)].astype(int)
    rng.shuffle(labels)
    return pd.DataFrame({
        "patient_id": np.arange(1, 804), "label": labels,
        "age": rng.integers(30, 90, 803), "bmd": rng.random(803),
        "t_value": rng.normal(-1.5, 1, 803), "T_L1-L4": rng.normal(-1.5, 1, 803),
    })
