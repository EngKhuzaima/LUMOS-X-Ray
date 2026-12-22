"""Calibrate detect() on real no-shift batches (Part D). Owner: Ammar (C).

    python scripts/calibrate.py --artifacts DIR --xray DIR --out DIR [--fast]

DIR for --artifacts holds model.pt, reference.npz/_manifest.csv, target.npz/_manifest.csv.
Reference = id_val AP. No-shift batches = ood_val AP, drawn without repeats.
Held-out images are never loaded. Writes calibration.json and no_shift_runs.csv.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lumos_shift import calibration as calib
from lumos_shift.config import load_config
from lumos_shift.detector import ALPHA_PER_TEST
from lumos_shift.tests_covariate import image_stats
from lumos_shift.tests_spurious import OccBatch

ap = argparse.ArgumentParser()
ap.add_argument("--artifacts", required=True)
ap.add_argument("--xray", required=True, help="folder with the LUMOS images (searched recursively)")
ap.add_argument("--out", required=True)
ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100])
ap.add_argument("--n-batches", type=int, default=100)
ap.add_argument("--fast", action="store_true", help="quick check: 5 batches, 20 images per pool")
args = ap.parse_args()

art, out = Path(args.artifacts), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
cfg = load_config()
seed = int(cfg["seed"])
t0 = time.time()

# image files by name, wherever the dataset put them
files = {p.stem: p for p in Path(args.xray).rglob("*.png")}
print(f"{len(files)} image files found", flush=True)


def load_role(pool: str, role: str) -> pd.DataFrame:
    d = np.load(art / f"{pool}.npz", allow_pickle=False)
    man = pd.read_csv(art / f"{pool}_manifest.csv")
    assert "heldout" not in set(man["split_role"]), "held-out rows must not be here"
    idx = man.index[(man.split_role == role) & (man.view == "AP")].to_numpy()
    if args.fast:
        idx = idx[:20]
    rows = man.loc[idx].reset_index(drop=True)
    rows["image_path"] = [str(files[Path(p).stem]) for p in rows.image_path]
    rows["z"], rows["probs"] = list(d["z"][idx]), list(d["probs"][idx])
    rows["y"] = d["y"][idx]
    return rows


def as_batch(rows: pd.DataFrame, model) -> OccBatch:
    from lumos_shift.spurious_models import model_outputs

    imgs = [np.array(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in rows.image_path]
    # occlusion outputs for test_spurious: the base model with one region hidden at a time
    z, probs, occ = model_outputs(model, rows, with_marker=False, cfg=cfg)
    gap = np.abs(probs - np.stack(rows.probs)).max()
    print(f"  {len(rows)} images; probs differ from the npz by at most {gap:.4f}", flush=True)
    return OccBatch(np.stack(rows.z), np.stack(rows.probs), rows.y.to_numpy(),
                    patient_id=rows.patient_id.to_numpy(),
                    meta={"img_stats": image_stats(imgs)}, occ=occ)


import torch  # noqa: E402
from lumos_shift.model import build_model  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(pretrained=False).to(device)
model.load_state_dict(torch.load(art / "model.pt", map_location=device, weights_only=True))
model.eval()

print("reference = id_val AP", flush=True)
reference = as_batch(load_role("reference", "id_val"), model)
print("no-shift pool = ood_val AP", flush=True)
pool = as_batch(load_role("target", "ood_val"), model)
print(f"outputs ready after {time.time() - t0:.0f}s", flush=True)

n_batches = 5 if args.fast else args.n_batches
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    runs = calib.no_shift_runs(reference, pool, args.sizes, n_batches, seed=seed)
runs.to_csv(out / "no_shift_runs.csv", index=False)

cal = calib.calibrate(runs, target_fpr=0.05)
cal["reference"], cal["pool"] = "id_val AP", "ood_val AP (no repeats)"
cal["pool_size"], cal["reference_size"] = len(pool), len(reference)
calib.save(cal, out / "calibration.json")

before = calib.false_alarm_rate(runs, ALPHA_PER_TEST)
after = calib.false_alarm_rate(runs, cal["alpha_per_test"])
print(f"\nper-test alpha: {ALPHA_PER_TEST:.4f} (0.05/4) -> {cal['alpha_per_test']:.4f} (calibrated)")
print(pd.DataFrame({"false alarms, 0.05/4": before, "false alarms, calibrated": after}).round(3))
print("\nshare of batches where each test fired alone at 0.05/4:")
print(runs.assign(fired=runs.p_value < ALPHA_PER_TEST)
      .pivot_table(index="size", columns="test", values="fired").round(3))
print(f"\ndone in {time.time() - t0:.0f}s -> {out}")
