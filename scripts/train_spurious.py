"""Train the three spurious-marker models (q = 0.6 / 0.8 / 0.95). Owner: Ammar (C).

    python scripts/train_spurious.py --data-root <lumos-xray> --out-dir <folder>
"""
import argparse

from lumos_shift.config import REPO_ROOT, load_config
from lumos_shift.spurious_models import run_all


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=cfg["paths"]["data_root"])
    ap.add_argument("--pools", default=str(REPO_ROOT / cfg["paths"]["pools_csv"]))
    ap.add_argument("--out-dir", default="/kaggle/working/spurious")
    ap.add_argument("--epochs", type=int, default=None, help="only for quick tests")
    args = ap.parse_args()
    if args.epochs is not None:
        cfg["model"]["epochs"] = args.epochs

    res = run_all(cfg, args.pools, args.data_root, args.out_dir)
    print("\n" + res.set_index("q").T.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
