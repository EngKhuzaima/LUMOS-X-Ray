"""Detection rate against batch size (Part C). Owner: Ammar (C).

Run the detectors on the spurious family and plot it:
    python scripts/batch_size_plot.py --spurious-dir <folder of train_spurious.py>

Plot finished tables from any member (no detectors are run):
    python scripts/batch_size_plot.py --tables a.csv b.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from lumos_shift.batch_size_curves import plot_family, run_curves, spurious_cases
from lumos_shift.config import REPO_ROOT, load_config
from lumos_shift.spurious_models import SEVERITIES


def main() -> None:
    cfg = load_config()
    det, qs = cfg["detection"], cfg["shifts"]["spurious"]["q"]
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--spurious-dir")
    src.add_argument("--tables", nargs="+")
    ap.add_argument("--out-csv", default=str(REPO_ROOT / "results/batch_size_spurious.csv"))
    ap.add_argument("--fig-dir", default=str(REPO_ROOT / "docs/figures"))
    ap.add_argument("--n-batches", type=int, default=det["n_batches_per_point"])
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    if args.tables:
        df = pd.concat([pd.read_csv(t, keep_default_na=False) for t in args.tables])
    else:
        df = run_curves(spurious_cases(args.spurious_dir, qs), det["batch_sizes"],
                        args.n_batches, det["alpha"], det["pca_dim"], args.n_perm,
                        cfg["seed"], args.jobs)
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False, float_format="%.4f")
        print(df.pivot_table(index=["family", "severity", "detector"], columns="batch_size",
                             values="detection_rate").round(2).to_string())
    for family in [f for f in df.family.unique() if f != "none"]:
        names = ({s: f"{s} (q = {q})" for s, q in zip(SEVERITIES, qs)}
                 if family == "spurious" else None)
        print(plot_family(df, family, Path(args.fig_dir) / f"batch_size_{family}.png",
                          names, det["alpha"]))


if __name__ == "__main__":
    main()
