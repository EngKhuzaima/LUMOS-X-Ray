"""Train the base ResNet-18 classifier on AP lumbar X-rays. Owner: Khuzaima (B)."""
from __future__ import annotations

import argparse
from pathlib import Path

from lumos_shift.config import REPO_ROOT, load_config
from lumos_shift.model import train


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=cfg["paths"]["data_root"])
    ap.add_argument("--pools", default=str(REPO_ROOT / cfg["paths"]["pools_csv"]))
    ap.add_argument("--out", default=str(Path(cfg["paths"]["artifacts"]) / "model.pt"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--weights-path", default=None)
    args = ap.parse_args()

    if args.epochs is not None:
        cfg["model"]["epochs"] = args.epochs

    res = train(
        cfg,
        pools_csv=args.pools,
        images_dir=args.data_root,
        out_path=args.out,
        pretrained=not args.no_pretrained,
        weights_path=args.weights_path,
    )
    print(f"\nBest epoch: {res['best_epoch']} (id_val macro-F1 = {res['best_val_f1']:.4f})")
    print("ID-val:", res["id_val"])
    print("ID-test:", res["id_test"])


if __name__ == "__main__":
    main()
