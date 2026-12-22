"""The three spurious-shift models, one per q (0.6 / 0.8 / 0.95). Owner: Ammar (C).

Same ResNet-18, split and settings as the base model (model.py). The only
difference is a white 16 x 16 corner marker that agrees with osteoporosis in q
of the training images, so the model can learn it as a shortcut.

Order of the image steps: resize -> rotate -> add marker -> normalize. Adding
the marker after the rotation keeps it square and fixed in the corner.

After training we save, for every reference and target AP image, the model
output WITHOUT the marker (m0) and WITH it (m1). Any batch, with any marker
assignment, can then be put together from these files without a GPU
(see compose_batch). The held-out pool is never loaded here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import set_seed
from .contracts import MANIFEST_COLUMNS, NPZ_KEYS, Batch
from .model import build_model, evaluate_loader, load_image_table, make_transforms
from .shifts_spurious import OSTEOPOROSIS, add_marker, assign_markers, marker_agreement
from .tests_spurious import OccBatch

SEVERITIES = ("mild", "medium", "strong")
REFERENCE_ROLES = ("train", "id_val", "id_test")     # marker agrees with the label
TARGET_ROLES = ("ood_val", "ood_test")               # marker is random
GRID = 7                                             # occlusion grid: 7 x 7 cells


def q_name(q: float) -> str:
    return f"q{round(100 * q):02d}"                  # 0.95 -> "q95"


# ----------------------------------------------------------------- who gets a marker
def assign_role_markers(df: pd.DataFrame, q: float, seed: int) -> pd.DataFrame:
    """Copy of df with a boolean 'marker' column, assigned separately per role.

    Reference roles follow the shortcut (agreement q). Target roles keep the
    training marker rate, but the marker has nothing to do with the label.
    """
    out = df.copy()
    out["marker"] = False
    rate = None
    for i, role in enumerate(REFERENCE_ROLES + TARGET_ROLES):
        mask = (out["role"] == role).to_numpy()
        if not mask.any():
            continue
        y = out.loc[mask, "label"].to_numpy()
        if role in REFERENCE_ROLES:
            marks = assign_markers(y, q, seed=seed + i)
            if role == "train":
                rate = float(marks.mean())
        else:
            if rate is None:
                raise ValueError("need train rows to know the marker rate")
            marks = assign_markers(y, q, seed=seed + i, keep_rate=rate)
        out.loc[mask, "marker"] = marks
    return out


def build_manifest(df: pd.DataFrame, q: float, severity: str, seed: int,
                   marker_size: int) -> pd.DataFrame:
    """The five GOOD partitions for one q, in the contract format."""
    m = df.rename(columns={"role": "split_role"}).copy()
    m["image_path"] = ["images/" + Path(p).name for p in m["image_path"]]
    m["family"] = "spurious"
    m["severity"] = severity
    m["params"] = [json.dumps({"q": q, "marker": bool(k), "marker_size": marker_size,
                               "corner": "top-left", "seed": seed}) for k in m["marker"]]
    return m[list(MANIFEST_COLUMNS)]


# ----------------------------------------------------------------- images
def _marker_loader(df, marks, cfg, train: bool, seed: int = 42):
    """Batches of (normalized image, label) with the marker drawn where marks is True."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    mcfg = cfg["model"]
    size = int(cfg["shifts"]["spurious"]["marker_size"])
    train_tf, eval_tf = make_transforms(mcfg["image_size"], mcfg["rotation_deg"])
    *before, normalize = (train_tf if train else eval_tf).transforms
    paths, labels = df["image_path"].tolist(), df["label"].astype(int).tolist()
    marks = np.asarray(marks, dtype=bool)

    class _Ds(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as im:
                x = im.convert("RGB")
            for step in before:
                x = step(x)
            if marks[i]:
                hwc = add_marker(x.permute(1, 2, 0).numpy(), size=size)
                x = torch.from_numpy(hwc).permute(2, 0, 1)
            return normalize(x), labels[i]

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(_Ds(), batch_size=int(mcfg["batch_size"]), shuffle=train,
                      num_workers=0, generator=gen if train else None)


# ----------------------------------------------------------------- training
def train_one(df: pd.DataFrame, q: float, cfg: dict, out_path: str | Path,
              pretrained: bool = True):
    """Train on the marked train role; keep the epoch with the best id_val macro-F1.

    df comes from assign_role_markers. Returns (model, history table).
    """
    import torch
    import torch.nn as nn

    seed = int(cfg["seed"])
    set_seed(seed)                # same start for every q, so only the marker differs
    tr, va = df[df["role"] == "train"], df[df["role"] == "id_val"]
    if tr.empty or va.empty:
        raise ValueError("need non-empty train and id_val splits")
    train_loader = _marker_loader(tr, tr["marker"], cfg, train=True, seed=seed)
    val_loader = _marker_loader(va, va["marker"], cfg, train=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["model"]["lr"]))
    loss_fn = nn.CrossEntropyLoss()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for epoch in range(1, int(cfg["model"]["epochs"]) + 1):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(y)
            seen += len(y)
        val = evaluate_loader(model, val_loader, device)
        history.append({"q": q, "epoch": epoch, "train_loss": total / seen,
                        "id_val_acc": val["accuracy"], "id_val_f1": val["macro_f1"]})
        print(f"q={q} epoch {epoch:02d} | loss {total / seen:.4f} | "
              f"id_val acc {val['accuracy']:.3f} | id_val f1 {val['macro_f1']:.3f}", flush=True)
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            torch.save(model.state_dict(), out)

    model.load_state_dict(torch.load(out, map_location=device, weights_only=True))
    return model, pd.DataFrame(history)


# ----------------------------------------------------------------- saving the outputs
def occlude(x, cell: int, grid: int = GRID):
    """Hide one grid cell of every image in x (n, 3, h, w) with that image's mean."""
    h, w = x.shape[-2:]
    r, c = divmod(cell, grid)
    out = x.clone()
    out[..., r * h // grid:(r + 1) * h // grid,
        c * w // grid:(c + 1) * w // grid] = x.mean(dim=(-2, -1), keepdim=True)
    return out


def model_outputs(model, df, with_marker: bool, cfg, grid: int = GRID):
    """z (n, 512), probs (n, 3) and occluded probs (n, grid * grid, 3)."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    loader = _marker_loader(df, np.full(len(df), with_marker), cfg, train=False)
    buf, z, probs, occ = [], [], [], []
    handle = model.fc.register_forward_hook(lambda m, inp, out: buf.append(inp[0]))
    try:
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                buf.clear()
                probs.append(torch.softmax(model(x), 1).cpu().numpy())
                z.append(buf[0].cpu().numpy())
                cells = [torch.softmax(model(occlude(x, k, grid)), 1).cpu().numpy()
                         for k in range(grid * grid)]
                occ.append(np.stack(cells, axis=1))
                buf.clear()
    finally:
        handle.remove()
    return np.concatenate(z), np.concatenate(probs), np.concatenate(occ)


def export_outputs(model, df, q: float, cfg, out_dir: str | Path) -> None:
    """Write <q>_<pool>_m0/m1.npz (contract format), _occ.npz and _table.csv."""
    out = Path(out_dir)
    for pool in ("reference", "target"):
        sub = df[df["pool"] == pool].reset_index(drop=True)
        occ = {}
        for m in (0, 1):
            z, probs, occ[f"m{m}"] = model_outputs(model, sub, bool(m), cfg)
            payload = {"z": z, "probs": probs,
                       "y": sub["label"].to_numpy(dtype=np.int64),
                       "patient_id": sub["patient_id"].to_numpy(dtype=np.int64),
                       "image_id": np.asarray(sub["image_id"].tolist(), dtype=str)}
            assert tuple(payload) == NPZ_KEYS
            np.savez(out / f"{q_name(q)}_{pool}_m{m}.npz", **payload)
        np.savez(out / f"{q_name(q)}_{pool}_occ.npz", **occ)
        sub[["patient_id", "image_id", "view", "label", "role", "marker"]].to_csv(
            out / f"{q_name(q)}_{pool}_table.csv", index=False)


def load_outputs(out_dir: str | Path, q: float, pool: str):
    """(no-marker batch, marker batch, table) written by export_outputs."""
    stem = Path(out_dir) / f"{q_name(q)}_{pool}"
    occ = np.load(f"{stem}_occ.npz")
    batches = []
    for m in ("m0", "m1"):
        b = Batch.from_npz(f"{stem}_{m}.npz")
        batches.append(OccBatch(b.z, b.probs, b.y, patient_id=b.patient_id, occ=occ[m]))
    return (*batches, pd.read_csv(f"{stem}_table.csv"))


def compose_batch(m0: Batch, m1: Batch, idx, marks) -> Batch:
    """Rows idx, taking the with-marker output where marks is True."""
    idx, marks = np.asarray(idx), np.asarray(marks, dtype=bool)
    occ0, occ1 = getattr(m0, "occ", None), getattr(m1, "occ", None)
    occ = None if occ0 is None or occ1 is None else np.where(
        marks[:, None, None], occ1[idx], occ0[idx])
    return OccBatch(z=np.where(marks[:, None], m1.z[idx], m0.z[idx]),
                    probs=np.where(marks[:, None], m1.probs[idx], m0.probs[idx]),
                    y=m0.y[idx], patient_id=m0.patient_id[idx], occ=occ)


# ----------------------------------------------------------------- was the shortcut learned?
def shortcut_check(out_dir: str | Path, q: float, seed: int = 42,
                   n_draws: int = 200) -> dict:
    """One results row for this q.

    The drop uses the SAME ood_test images twice: marker following the label
    (agreement q), then marker random. Only the marker link changes, so patient
    differences cannot explain the drop. Mean and std over n_draws marker draws.
    """
    r0, r1, rt = load_outputs(out_dir, q, "reference")
    t0, t1, tt = load_outputs(out_dir, q, "target")
    rate = float(rt.loc[rt["role"] == "train", "marker"].mean())
    idt = np.flatnonzero(rt["role"] == "id_test")
    ood = np.flatnonzero(tt["role"] == "ood_test")

    rng = np.random.default_rng(seed)
    acc = lambda b: float((b.pred == b.y).mean())
    id_acc, works, broken = [], [], []
    for _ in range(n_draws):
        s = rng.integers(1e9, size=3)
        id_acc.append(acc(compose_batch(r0, r1, idt, assign_markers(r0.y[idt], q, s[0]))))
        works.append(acc(compose_batch(t0, t1, ood, assign_markers(t0.y[ood], q, s[1]))))
        broken.append(acc(compose_batch(t0, t1, ood, assign_markers(
            t0.y[ood], q, s[2], keep_rate=rate))))
    drop = np.array(works) - np.array(broken)
    train = rt[rt["role"] == "train"]
    return {
        "q": q,
        "q_realised_train": marker_agreement(train["label"], train["marker"]),
        "marker_rate": rate,
        "id_test_acc": np.mean(id_acc), "id_test_std": np.std(id_acc, ddof=1),
        "ood_acc_marker_works": np.mean(works), "works_std": np.std(works, ddof=1),
        "ood_acc_marker_random": np.mean(broken), "random_std": np.std(broken, ddof=1),
        "drop": drop.mean(), "drop_std": drop.std(ddof=1),
        # same images, marker added: does the model lean towards osteoporosis?
        "p_osteo_without": t0.probs[ood, OSTEOPOROSIS].mean(),
        "p_osteo_with": t1.probs[ood, OSTEOPOROSIS].mean(),
        "pred_changed": float((t0.pred[ood] != t1.pred[ood]).mean()),
    }


def run_all(cfg: dict, pools_csv: str | Path, images_dir: str | Path,
            out_dir: str | Path, pretrained: bool = True) -> pd.DataFrame:
    """Train, export and check every q in the config. Returns the results table."""
    out = Path(out_dir)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    seed, spur = int(cfg["seed"]), cfg["shifts"]["spurious"]
    base = load_image_table(pools_csv, images_dir, view="AP", allow_heldout=False)
    assert "heldout" not in set(base["pool"])

    rows, histories = [], []
    for severity, q in zip(SEVERITIES, spur["q"]):
        df = assign_role_markers(base, q, seed)
        build_manifest(df, q, severity, seed, spur["marker_size"]).to_csv(
            out / "manifests" / f"spurious_{severity}.csv", index=False)
        model, hist = train_one(df, q, cfg, out / f"spurious_{q_name(q)}.pt", pretrained)
        export_outputs(model, df, q, cfg, out)
        rows.append({"severity": severity, **shortcut_check(out, q, seed),
                     "best_epoch": int(hist.loc[hist["id_val_f1"].idxmax(), "epoch"])})
        histories.append(hist)
        # written after every q, so an interrupted run keeps what is finished
        pd.DataFrame(rows).to_csv(out / "spurious_results.csv", index=False)
        pd.concat(histories).to_csv(out / "spurious_history.csv", index=False)
    return pd.DataFrame(rows)
