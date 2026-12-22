# loading the clinical sheet + splitting patients into pools
#
# careful: the label comes from the T-score, so no DXA column (bmd, bmc, s_, t_value,
# T_, Z_, avgh, avgw) should ever go into a model or detector. T-scores are only
# used in shifts_label.py to make the concept-shift labels.
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .contracts import MODEL_INPUT_COLUMNS

DXA_PATTERN = re.compile(r"^(bmd|bmc|s_|t_value|T_|Z_|avgh|avgw)")


def load_metadata(xlsx_path):
    df = pd.read_excel(xlsx_path)
    return df.rename(columns={"Osteoporosis": "label"})


def dxa_columns(df):
    return [c for c in df.columns if DXA_PATTERN.match(c)]


def model_table(images):
    # keep only what the model is allowed to see
    missing = [c for c in MODEL_INPUT_COLUMNS if c not in images.columns]
    if missing:
        raise KeyError(f"missing columns {missing}")
    return images[list(MODEL_INPUT_COLUMNS)].copy()


def _split_roles(df, roles, seed):
    names = list(roles)
    shares = np.array(list(roles.values()), float)
    out = pd.Series(index=df.index, dtype=object)
    remaining = df
    for i, name in enumerate(names[:-1]):
        share = shares[i] / shares[i:].sum()
        take, remaining = train_test_split(remaining, train_size=share,
                                           stratify=remaining["label"], random_state=seed)
        out[take.index] = name
    out[remaining.index] = names[-1]
    return out


def make_pools(meta, cfg_split, seed):
    # split by patient (never by image), stratified on label
    pats = meta[["patient_id", "label"]].drop_duplicates("patient_id")
    fr = cfg_split["pools"]

    ref, rest = train_test_split(pats, train_size=fr["reference"],
                                 stratify=pats["label"], random_state=seed)
    tgt_share = fr["target"] / (fr["target"] + fr["heldout"])
    tgt, held = train_test_split(rest, train_size=tgt_share,
                                 stratify=rest["label"], random_state=seed)

    ref = ref.assign(pool="reference", role=_split_roles(ref, cfg_split["reference_roles"], seed))
    tgt = tgt.assign(pool="target", role=_split_roles(tgt, cfg_split["target_roles"], seed))
    held = held.assign(pool="heldout", role="heldout")
    pools = pd.concat([ref, tgt, held]).sort_values("patient_id")
    return pools[["patient_id", "label", "pool", "role"]].reset_index(drop=True)


def load_pools(path, allow_heldout=False):
    # held-out patients stay hidden until the final evaluation
    pools = pd.read_csv(path)
    if not allow_heldout:
        pools = pools[pools["pool"] != "heldout"]
    return pools.reset_index(drop=True)
