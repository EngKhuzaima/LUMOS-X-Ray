# part B manifests in the GOOD format: train / id_val / id_test come from the
# reference pool as they are, ood_val / ood_test come from the target pool with
# the shift applied. one csv per family and severity.
# (spurious ones are made by Ammar's spurious_models.py, same columns)
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import MANIFEST_COLUMNS
from .shifts_covariate import LATERAL_FRAC
from .shifts_label import SEVERITIES, draw_batch, relabel_concept

ID_ROLES = ["train", "id_val", "id_test"]
OOD_ROLES = ["ood_val", "ood_test"]


def image_table(images, pools):
    # one row per image, with pool, role and label from pools.csv
    df = images[images.image_index.isin([1, 2])].copy()
    df["view"] = df.image_index.map({1: "AP", 2: "lateral"})
    df = df.merge(pools[["patient_id", "label", "pool", "role"]], on="patient_id")
    df = df[df.pool != "heldout"].rename(columns={"role": "split_role"})
    return df[["patient_id", "image_path", "view", "label", "split_role"]].reset_index(drop=True)


def _id_part(table):
    ap = table[(table.view == "AP") & table.split_role.isin(ID_ROLES)].copy()
    ap["params"] = "{}"
    return ap


def _finish(df, family, severity):
    df = df.copy()
    df["family"] = family
    df["severity"] = severity
    return df[list(MANIFEST_COLUMNS)].reset_index(drop=True)


def acquisition_manifests(table, seed=42):
    out = {}
    ood = table[(table.view == "AP") & table.split_role.isin(OOD_ROLES)]
    for level, sev in enumerate(SEVERITIES):
        rng = np.random.default_rng(seed + level)
        o = ood.copy()
        # own noise seed per image so the shifted image can be made again later
        o["params"] = [json.dumps({"level": level, "seed": int(s)})
                       for s in rng.integers(1e9, size=len(o))]
        out[sev] = _finish(pd.concat([_id_part(table), o]), "acquisition", sev)
    return out


def view_manifests(table, seed=42):
    out = {}
    for level, sev in enumerate(SEVERITIES):
        frac = LATERAL_FRAC[level]
        parts = []
        for role in OOD_ROLES:
            ap = table[(table.view == "AP") & (table.split_role == role)]
            lat = table[(table.view == "lateral") & (table.split_role == role)]
            pids = ap.patient_id.unique()
            rng = np.random.default_rng(seed + level)
            n_lat = int(round(len(pids) * frac))
            to_lat = set(rng.choice(lat.patient_id.unique(), size=min(n_lat, lat.patient_id.nunique()),
                                    replace=False))
            # same patients, but some of them now come with their lateral image
            parts.append(pd.concat([ap[~ap.patient_id.isin(to_lat)], lat[lat.patient_id.isin(to_lat)]]))
        o = pd.concat(parts)
        o["params"] = json.dumps({"lateral_frac": frac})
        out[sev] = _finish(pd.concat([_id_part(table), o]), "view", sev)
    return out


def label_manifests(table, cfg=None, seed=42):
    out = {}
    for sev in SEVERITIES:
        parts = []
        for role in OOD_ROLES:
            ap = table[(table.view == "AP") & (table.split_role == role)].reset_index(drop=True)
            # resample to the new class mix, same size as the pool (with replacement)
            parts.append(draw_batch(ap, sev, n=len(ap), seed=seed, cfg=cfg))
        o = pd.concat(parts)
        mix = (cfg["shifts"]["label"]["mix"][SEVERITIES.index(sev)] if cfg else None)
        o["params"] = json.dumps({"mix": mix, "with_replacement": True})
        out[sev] = _finish(pd.concat([_id_part(table), o]), "label", sev)
    return out


def concept_manifests(table, xlsx, cfg=None):
    out, info = {}, []
    cutoffs = cfg["shifts"]["concept"]["osteoporosis_cutoff"]
    ood = table[(table.view == "AP") & table.split_role.isin(OOD_ROLES)].reset_index(drop=True)
    for sev, cut in zip(SEVERITIES, cutoffs):
        o = ood.copy()
        o["label"], i = relabel_concept(o, xlsx, cut)    # same images, new rule for the label
        o["params"] = json.dumps({"cutoff": cut})
        out[sev] = _finish(pd.concat([_id_part(table), o]), "concept", sev)
        info.append({"severity": sev, **i})
    return out, pd.DataFrame(info)


def save(manifests, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for (family, sev), df in manifests.items():
        df.to_csv(out_dir / f"{family}_{sev}.csv", index=False)


def summary(df):
    # rows per split role + class mix of id_test vs ood_test (what the brief asks to report)
    row = {"family": df.family.iloc[0], "severity": df.severity.iloc[0]}
    row.update(df.split_role.value_counts().reindex(ID_ROLES + OOD_ROLES).to_dict())
    for role in ["id_test", "ood_test"]:
        p = df[df.split_role == role].label.value_counts(normalize=True).reindex([0, 1, 2]).fillna(0)
        row[f"p_y_{role}"] = [round(float(x), 2) for x in p]
    a = np.array(row["p_y_id_test"])
    b = np.array(row["p_y_ood_test"])
    row["tv_distance"] = round(0.5 * float(np.abs(a - b).sum()), 3)
    row["lateral_share_ood"] = round(float((df[df.split_role.isin(OOD_ROLES)].view == "lateral").mean()), 2)
    return row
