import pandas as pd
import pytest

from lumos_shift.contracts import MODEL_INPUT_COLUMNS
from lumos_shift.data import dxa_columns, model_table

REAL_COLUMNS = ["patient_id", "age", "gender", "ethnicity", "height", "weight", "BMI",
                "Osteoporosis", "bmd", "bmd_L1-L4", "bmc_L1-L4", "s_L1-L4", "t_value",
                "T_L1-L4", "Z_L1-L4", "avgh_L1-L4", "avgw_L1-L4"]


def test_dxa_columns_detected():
    df = pd.DataFrame(columns=REAL_COLUMNS)
    found = set(dxa_columns(df))
    assert found == {"bmd", "bmd_L1-L4", "bmc_L1-L4", "s_L1-L4", "t_value",
                     "T_L1-L4", "Z_L1-L4", "avgh_L1-L4", "avgw_L1-L4"}


def test_model_table_keeps_only_allowed_columns():
    df = pd.DataFrame({"patient_id": [1], "image_path": ["a.png"], "view": ["AP"],
                       "label": [2], "t_value": [-3.0], "bmd": [0.7]})
    out = model_table(df)
    assert list(out.columns) == list(MODEL_INPUT_COLUMNS)
    assert not dxa_columns(out)


def test_model_table_refuses_missing_columns():
    with pytest.raises(KeyError):
        model_table(pd.DataFrame({"patient_id": [1]}))
