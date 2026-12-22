"""Extract embeddings (512-d penultimate layer) + softmax for every image and
save them in the contract .npz format (contracts.NPZ_KEYS).

Owner: Khuzaima (B).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .config import REPO_ROOT, load_config, set_seed
from .contracts import NPZ_KEYS
from .data import dxa_columns
from .model import build_model, load_image_table, make_transforms


def extract(model, image_paths, batch_size: int = 64,
            image_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Returns z (n, 512) and probs (n, 3)."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    paths = [str(p) for p in image_paths]
    if not paths:
        return np.zeros((0, 512), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)

    _, eval_tf = make_transforms(image_size=image_size)

    class _ImgDs(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as im:
                return eval_tf(im.convert("RGB"))

    loader = DataLoader(_ImgDs(), batch_size=batch_size, shuffle=False, num_workers=0)
    device = next(model.parameters()).device
    model.eval()

    feats, probs_list = [], []
    buf = []

    def _hook(_mod, inp, _out):
        buf.append(inp[0].detach().cpu())

    handle = model.fc.register_forward_hook(_hook)
    try:
        with torch.no_grad():
            for x in loader:
                buf.clear()
                logits = model(x.to(device))
                probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
                feats.append(buf[0].numpy())
    finally:
        handle.remove()

    z = np.concatenate(feats, axis=0).astype(np.float32)
    probs = np.concatenate(probs_list, axis=0).astype(np.float32)
    return z, probs


def extract_pools(cfg: dict, model_path: str | Path, pools_csv: str | Path,
                  images_dir: str | Path, out_dir: str | Path,
                  pool: str = "all", batch_size: int = 64) -> dict[str, Path]:
    allow_heldout = bool(cfg["split"].get("allow_heldout", False))
    if pool == "heldout":
        if not allow_heldout:
            raise PermissionError("heldout pool is locked (allow_heldout is false in config.yaml)")
        target_pools = ("heldout",)
    elif pool == "all":
        target_pools = ("reference", "target")
    elif pool in ("reference", "target"):
        target_pools = (pool,)
    else:
        raise ValueError(f"unknown pool {pool!r}")

    import torch

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    df = load_image_table(pools_csv, images_dir, view=None, allow_heldout=(pool == "heldout"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    image_size = int(cfg["model"]["image_size"])
    written = {}

    for p_name in target_pools:
        sub = df[df["pool"] == p_name].reset_index(drop=True)
        z, probs = extract(model, sub["image_path"].tolist(),
                           batch_size=batch_size, image_size=image_size)
        payload = {
            "z": z,
            "probs": probs,
            "y": sub["label"].to_numpy(dtype=np.int64),
            "patient_id": sub["patient_id"].to_numpy(dtype=np.int64),
            "image_id": np.asarray(sub["image_id"].tolist(), dtype=str),
        }
        assert tuple(payload.keys()) == NPZ_KEYS
        npz_path = out / f"{p_name}.npz"
        np.savez(npz_path, **payload)

        meta = sub.rename(columns={"role": "split_role"})[
            ["patient_id", "image_path", "image_id", "view", "label", "split_role"]
        ]
        assert not dxa_columns(meta)
        meta.to_csv(out / f"{p_name}_manifest.csv", index=False)
        written[p_name] = npz_path
        print(f"wrote {npz_path}: z={z.shape}, probs={probs.shape}", flush=True)

    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--pools", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--pool", default="all",
                    choices=["all", "reference", "target", "heldout"])
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    cfg = load_config(args.config)
    artifacts = Path(args.out_dir or cfg["paths"]["artifacts"])
    model_path = Path(args.model or (artifacts / "model.pt"))
    data_root = args.data_root or cfg["paths"]["data_root"]
    pools_csv = args.pools or str(REPO_ROOT / cfg["paths"]["pools_csv"])
    extract_pools(cfg, model_path, pools_csv, data_root, artifacts,
                  pool=args.pool, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
