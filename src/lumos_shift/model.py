"""Base classifier: ImageNet ResNet-18, 3 classes, AP view only.

Owner: Khuzaima (B). torch is imported lazily so CPU-only tests still run.
Rotation <= 5 deg is the only augmentation (no brightness/contrast/noise).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import set_seed
from .contracts import N_CLASSES
from .data import load_pools, model_table

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIEW_MAP = {1: "AP", 2: "lateral"}
IMG_NAME_RE = re.compile(r"^(\d+)_(\d+)\.png$", re.IGNORECASE)


def build_model(n_classes: int = N_CLASSES, pretrained: bool = True,
                weights_path: str | None = None):
    import torch
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    if weights_path:
        m = resnet18(weights=None)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        m.load_state_dict(state, strict=False)
    else:
        m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def make_transforms(image_size: int = 224, rotation_deg: float = 5.0):
    from torchvision import transforms

    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(rotation_deg),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def _scan_images(images_dir: Path) -> pd.DataFrame:
    csv_path = images_dir / "images.csv"
    root = images_dir
    if not csv_path.exists() and (images_dir.parent / "images.csv").exists():
        csv_path = images_dir.parent / "images.csv"
        root = images_dir.parent

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df["view"] = df["image_index"].map(VIEW_MAP)
        df = df.dropna(subset=["view"]).copy()
        df["image_path"] = df["image_path"].map(lambda p: str(root / p))
        df["image_id"] = df["image_path"].map(lambda p: Path(p).stem)
        return df[["patient_id", "image_index", "image_path", "image_id", "view"]]

    rows = []
    search_dir = images_dir / "images" if (images_dir / "images").is_dir() else images_dir
    for p in sorted(search_dir.glob("*.png")):
        m = IMG_NAME_RE.match(p.name)
        if not m:
            continue
        pid, idx = int(m.group(1)), int(m.group(2))
        view = VIEW_MAP.get(idx)
        if view is None:
            continue
        rows.append({
            "patient_id": pid,
            "image_index": idx,
            "image_path": str(p),
            "image_id": p.stem,
            "view": view,
        })
    return pd.DataFrame(rows)


def load_image_table(pools_csv: str | Path, images_dir: str | Path,
                     view: str | None = None,
                     allow_heldout: bool = False) -> pd.DataFrame:
    pools = load_pools(pools_csv, allow_heldout=allow_heldout)
    imgs = _scan_images(Path(images_dir))
    df = imgs.merge(pools, on="patient_id", how="inner")
    if view is not None:
        df = df[df["view"] == view]
    df = df.sort_values(["patient_id", "image_index"]).reset_index(drop=True)
    # check contract columns (guarantees no DXA columns enter model inputs)
    _ = model_table(df)
    return df[["patient_id", "image_path", "image_id", "view", "label", "pool", "role"]]


def _make_loader(df: pd.DataFrame, transform, batch_size: int, shuffle: bool,
                 seed: int = 42):
    import torch
    from torch.utils.data import DataLoader, Dataset

    paths = df["image_path"].tolist()
    labels = df["label"].astype(int).tolist()

    class _Ds(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as im:
                x = transform(im.convert("RGB"))
            return x, labels[i]

    gen = torch.Generator().manual_seed(seed)
    return DataLoader(_Ds(), batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, generator=gen if shuffle else None)


def evaluate_loader(model, loader, device) -> dict:
    import torch

    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
            ys.append(y.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(N_CLASSES))
        ).tolist(),
    }


def train(cfg: dict, pools_csv: str, images_dir: str, out_path: str,
          pretrained: bool = True, weights_path: str | None = None) -> dict:
    """Train on role == 'train' (AP images), early-stop on id_val macro-F1."""
    import torch
    import torch.nn as nn

    seed = int(cfg["seed"])
    set_seed(seed)
    mcfg = cfg["model"]
    df = load_image_table(pools_csv, images_dir, view=mcfg["view"], allow_heldout=False)

    train_df = df[df["role"] == "train"].reset_index(drop=True)
    val_df = df[df["role"] == "id_val"].reset_index(drop=True)
    test_df = df[df["role"] == "id_test"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError("need non-empty train and id_val splits")

    train_tf, eval_tf = make_transforms(mcfg["image_size"], mcfg["rotation_deg"])
    bs = int(mcfg["batch_size"])
    train_loader = _make_loader(train_df, train_tf, bs, shuffle=True, seed=seed)
    val_loader = _make_loader(val_df, eval_tf, bs, shuffle=False)
    test_loader = _make_loader(test_df, eval_tf, bs, shuffle=False) if not test_df.empty else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(N_CLASSES, pretrained=pretrained, weights_path=weights_path).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(mcfg["lr"]))
    loss_fn = nn.CrossEntropyLoss()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0
    history = []

    for epoch in range(1, int(mcfg["epochs"]) + 1):
        model.train()
        total_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        val_m = evaluate_loader(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(n_seen, 1),
            "id_val_acc": val_m["accuracy"],
            "id_val_f1": val_m["macro_f1"],
        }
        history.append(row)
        print(f"epoch {epoch:02d} | loss {row['train_loss']:.4f} | "
              f"id_val acc {row['id_val_acc']:.4f} | id_val f1 {row['id_val_f1']:.4f}",
              flush=True)

        if row["id_val_f1"] > best_f1:
            best_f1 = row["id_val_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), out)

    model.load_state_dict(torch.load(out, map_location=device, weights_only=True))
    id_val = evaluate_loader(model, val_loader, device)
    id_test = evaluate_loader(model, test_loader, device) if test_loader else None

    pd.DataFrame(history).to_csv(out.parent / "train_history.csv", index=False)
    summary = {
        "best_epoch": best_epoch,
        "best_val_f1": best_f1,
        "history": history,
        "id_val": id_val,
        "id_test": id_test,
        "model_path": str(out),
    }
    with open(out.parent / "train_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
