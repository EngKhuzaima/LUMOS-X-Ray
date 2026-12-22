"""Part E: the single run on the held-out batches. Owner: Ammar (C).

    python scripts/run_exam.py --artifacts DIR --spurious-dir DIR --xray DIR --out DIR

--artifacts     model.pt + reference_manifest.csv (base model, id_val reference)
--spurious-dir  spurious_q60.pt, spurious_q95.pt (the cheating models)
--xray          folder searched for the LUMOS PNGs
Reference = id_val AP (as in the calibration). Batches = manifests/eval (held-out only).
Nothing here is tuned: detect() uses results/calibration.json as it is.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lumos_shift import calibration as calib
from lumos_shift.config import REPO_ROOT, load_config
from lumos_shift.evaluate import summarize
from lumos_shift.exam import OutputCache, load_gray, run_exam
from lumos_shift.shifts_spurious import assign_markers

ap = argparse.ArgumentParser()
ap.add_argument("--artifacts", required=True)
ap.add_argument("--spurious-dir", required=True)
ap.add_argument("--xray", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--manifests", default=str(REPO_ROOT / "manifests" / "eval"))
ap.add_argument("--calibration", default=str(calib.DEFAULT_PATH))
ap.add_argument("--dry-run", action="store_true",
                help="check only: 2 batches per family, 8 images each, results marked DRY RUN")
args = ap.parse_args()

out = Path(args.out)
if (out / "exam_results.csv").exists() and not args.dry_run:
    sys.exit(f"{out}/exam_results.csv exists: the exam is run once only")
out.mkdir(parents=True, exist_ok=True)
cfg = load_config()
seed = int(cfg["seed"])
cal = calib.load(args.calibration)
assert cal is not None, "calibration.json missing"
t0 = time.time()

import torch  # noqa: E402
from lumos_shift.model import build_model  # noqa: E402

torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    m = build_model(pretrained=False).to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return m.eval()


art, spur = Path(args.artifacts), Path(args.spurious_dir)
models = {"base": load_model(art / "model.pt"),
          "q60": load_model(spur / "spurious_q60.pt"),
          "q95": load_model(spur / "spurious_q95.pt")}
files = {p.stem: p for p in Path(args.xray).rglob("*.png")}
print(f"{len(files)} image files, device {device}", flush=True)

# reference = id_val AP; for the q-models the marker follows the label q of the time, as in training
man = pd.read_csv(art / "reference_manifest.csv")
ref_rows = man[(man.split_role == "id_val") & (man.view == "AP")].reset_index(drop=True)
assert "heldout" not in set(man.split_role)
y_ref = ref_rows.label.to_numpy()
cache = OutputCache(cfg)
references = {}
for name, q in (("base", None), ("q60", 0.6), ("q95", 0.95)):
    marks = np.zeros(len(ref_rows), bool) if q is None else assign_markers(y_ref, q, seed=seed)
    items = [((p, "raw", bool(m)), (lambda f=files[Path(p).stem]: load_gray(f)), bool(m))
             for p, m in zip(ref_rows.image_path, marks)]
    cache.fill(name, models[name], items)
    references[name] = cache.batch(name, [k for k, _, _ in items], y_ref)
    print(f"reference for {name}: {len(items)} id_val images ({time.time() - t0:.0f}s)", flush=True)

index = pd.read_csv(Path(args.manifests) / "index.csv")
manifests = args.manifests
if args.dry_run:   # tiny copies of a few batches, so the check is quick
    index = index.groupby(["family", "severity"]).head(1).reset_index(drop=True)
    manifests = out / "dry_manifests"
    manifests.mkdir(exist_ok=True)
    for f in index.file:
        pd.read_csv(Path(args.manifests) / f).head(8).to_csv(manifests / f, index=False)

results = run_exam(index, manifests, files, models, references, cal, cache,
                   log=lambda s: print(f"{s} ({time.time() - t0:.0f}s)", flush=True))
tag = "dry_" if args.dry_run else ""
results.to_csv(out / f"{tag}exam_results.csv", index=False)

per_draw, table = summarize(results)
per_draw.to_csv(out / f"{tag}exam_per_draw.csv", index=False)
table.to_csv(out / f"{tag}exam_summary.csv")
types = ["none", "covariate", "label", "concept", "spurious", "mixed"]
confusion = pd.crosstab(results.true_type, results.pred_type).reindex(
    index=types[:-1], columns=types, fill_value=0)
confusion.to_csv(out / f"{tag}exam_confusion.csv")
rates = results.groupby(["family", "severity"]).agg(
    detected=("shift_detected", "mean"), type_correct=("pred_type", "size"),
    acc_drop=("acc_drop", "mean"), severity=("pred_severity", "mean"))
rates["type_correct"] = (results.true_type == results.pred_type).groupby(
    [results.family, results.severity]).mean()
rates.round(3).to_csv(out / f"{tag}exam_by_family.csv")

print("\n" + ("DRY RUN (not the exam)\n" if args.dry_run else "") + "Part E summary")
print(table.to_string())
print("\nshift type, true (rows) vs predicted (columns)")
print(confusion.to_string())
print("\nby family and severity")
print(rates.round(3).to_string())
print(f"\ndone in {time.time() - t0:.0f}s -> {out}")
