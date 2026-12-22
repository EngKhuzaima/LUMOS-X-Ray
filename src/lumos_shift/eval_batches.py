# part E batches - built ONLY from the held-out patients, mild + strong of each family,
# 5 draws each. we save manifests (csv) now and run the detector on them once on 12 dec.
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .shifts_label import who_label
from .shifts_spurious import assign_markers

N = 100          # images per batch
DRAWS = 5

# mild, strong
SEVERITY = {
    "acquisition": [0, 2],                                  # level
    "view": [0.25, 1.0],                                    # lateral fraction
    "label": [[0.25, 0.30, 0.45], [0.05, 0.15, 0.80]],      # class mix
    "concept": [-2.0, -1.5],                                # osteoporosis cutoff
    "spurious": [0.6, 0.95],                                # q of the model it's tested on
}


def _resample_mix(rows, mix, n, rng):
    parts = []
    for k, share in enumerate(mix):
        cls = rows[rows.label == k]
        m = int(round(n * share))
        parts.append(cls.sample(m, replace=m > len(cls), random_state=rng.integers(1e9)))
    return pd.concat(parts)


def make_batch(family, sev, ap, lat, meta, n, rng):
    if family == "view":
        n_lat = int(round(n * SEVERITY["view"][sev]))
        b = pd.concat([ap.sample(n - n_lat, replace=True, random_state=rng.integers(1e9)),
                       lat.sample(n_lat, replace=n_lat > len(lat), random_state=rng.integers(1e9))])
        b["params"] = json.dumps({"lateral_frac": SEVERITY["view"][sev]})
    elif family == "label":
        b = _resample_mix(ap, SEVERITY["label"][sev], n, rng)
        b["params"] = json.dumps({"mix": SEVERITY["label"][sev]})
    else:
        b = ap.sample(n, replace=n > len(ap), random_state=rng.integers(1e9)).copy()
        if family == "acquisition":
            # each image gets its own noise seed so the batch can be rebuilt exactly
            seeds = rng.integers(1e9, size=len(b))
            b["params"] = [json.dumps({"level": SEVERITY["acquisition"][sev], "seed": int(s)}) for s in seeds]
        elif family == "concept":
            cut = SEVERITY["concept"][sev]
            t = b.patient_id.map(meta.set_index("patient_id").t_value)
            b["label"] = who_label(t, osteoporosis_cutoff=cut)   # same images, new labels
            b["params"] = json.dumps({"cutoff": cut})
        elif family == "spurious":
            q = SEVERITY["spurious"][sev]
            # train marker rate for this q, but now the marker has nothing to do with the label
            p_osteo = (meta.label == 2).mean()
            rate = q * p_osteo + (1 - q) * (1 - p_osteo)
            marks = assign_markers(b.label.values, q=0.5, seed=int(rng.integers(1e9)), keep_rate=rate)
            b["params"] = [json.dumps({"q": q, "marker": bool(m)}) for m in marks]
        else:
            b["params"] = "{}"
    b = b.sample(frac=1, random_state=rng.integers(1e9)).reset_index(drop=True)
    b["family"] = family
    b["severity"] = ["mild", "strong"][sev] if family != "none" else "none"
    b["split_role"] = "heldout"
    return b


def build_all(images, pools, meta, out_dir, seed=2026):
    # images: patient_id, image_path, view, label  (only held-out patients are used)
    held = pools.loc[pools.pool == "heldout", "patient_id"]
    imgs = images[images.patient_id.isin(held)]
    ap, lat = imgs[imgs.view == "AP"], imgs[imgs.view == "lateral"]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cols = ["patient_id", "image_path", "view", "label", "split_role", "family", "severity", "params"]
    index = []
    jobs = [("none", 0)] + [(f, s) for f in SEVERITY for s in (0, 1)]
    for family, sev in jobs:
        for d in range(DRAWS):
            b = make_batch(family, sev, ap, lat, meta, N, rng)
            name = f"{family}_{b.severity[0]}_d{d}.csv"
            b[cols].to_csv(out_dir / name, index=False)
            index.append({"file": name, "family": family, "severity": b.severity[0], "draw": d, "n": len(b)})
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    return pd.DataFrame(index)
