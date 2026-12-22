import numpy as np
import pytest

from lumos_shift.contracts import Batch, validate_detect_output, validate_test_output


def test_batch_shapes():
    b = Batch(z=np.zeros((4, 8)), probs=np.full((4, 3), 1 / 3), y=[0, 1, 2, 0])
    assert len(b) == 4 and len(b.subset([0, 1])) == 2
    with pytest.raises(ValueError):
        Batch(z=np.zeros((4, 8)), probs=np.zeros((3, 3)))


def test_detect_contract():
    ok = {"shift_detected": False, "p_value": 0.5, "severity": 0.0,
          "implicated_attributes": [], "shift_type": "none"}
    validate_detect_output(ok)
    with pytest.raises(ValueError):
        validate_detect_output({**ok, "shift_type": "weird"})
    with pytest.raises(ValueError):
        validate_detect_output({**ok, "shift_detected": True})


def test_test_contract():
    validate_test_output({"p_value": 0.1, "statistic": 2.0, "attributes": []})
    with pytest.raises(KeyError):
        validate_test_output({"p_value": 0.1})
