"""Part E: run detect() once on the held-out batches (manifests/eval). Owner: Ammar (C).

For every batch: rebuild its images from the manifest (acquisition noise, lateral
images, the corner marker, new labels), run the right model (base model; the
q-model for spurious batches), then detect() with the calibration.
Every image is computed once and reused, because the occlusion outputs are slow.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .contracts import Batch
from .detector import detect
from .shifts_covariate import acquisition
from .shifts_spurious import add_marker
from .spurious_models import GRID, occlude
from .tests_covariate import image_stats
from .tests_spurious import OccBatch

FAMILY_TYPE = {"none": "none", "acquisition": "covariate", "view": "covariate",
               "label": "label", "concept": "concept", "spurious": "spurious"}
SEVERITY_RANK = {"none": 0, "mild": 1, "strong": 2}


def load_gray(path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0


class OutputCache:
    """Model outputs (z, probs, occ) and image stats, one entry per distinct image."""

    def __init__(self, cfg: dict, image_size: int | None = None, grid: int = GRID,
                 batch_size: int = 32):
        self.cfg, self.grid, self.batch_size = cfg, grid, batch_size
        self.image_size = image_size or int(cfg["model"]["image_size"])
        self.marker_size = int(cfg["shifts"]["spurious"]["marker_size"])
        self.store: dict = {}

    def _tensor(self, gray: np.ndarray, marker: bool):
        import torch
        from torchvision import transforms as T

        from .model import IMAGENET_MEAN, IMAGENET_STD

        pil = Image.fromarray((np.clip(gray, 0, 1) * 255).round().astype(np.uint8)).convert("RGB")
        x = T.ToTensor()(T.Resize((self.image_size, self.image_size))(pil))
        if marker:   # same place as in training: after resize, before normalizing
            hwc = add_marker(x.permute(1, 2, 0).numpy(), size=self.marker_size)
            x = torch.from_numpy(hwc).permute(2, 0, 1)
        return T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x)

    def fill(self, model_name: str, model, items: list[tuple]) -> None:
        """items: (key, gray_image_fn, marker). Computes the ones not cached yet."""
        import torch

        todo = [it for it in items if (model_name, it[0]) not in self.store]
        todo = list({it[0]: it for it in todo}.values())
        device = next(model.parameters()).device
        model.eval()
        for s in range(0, len(todo), self.batch_size):
            chunk = todo[s:s + self.batch_size]
            grays = [fn() for _, fn, _ in chunk]
            x = torch.stack([self._tensor(g, m) for g, (_, _, m) in zip(grays, chunk)]).to(device)
            buf = []
            handle = model.fc.register_forward_hook(lambda m, inp, out: buf.append(inp[0]))
            try:
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1).cpu().numpy()
                    z = buf[0].cpu().numpy()
                    occ = np.stack([torch.softmax(model(occlude(x, k, self.grid)), 1).cpu().numpy()
                                    for k in range(self.grid * self.grid)], axis=1)
            finally:
                handle.remove()
            stats = image_stats(grays)
            for i, (key, _, _) in enumerate(chunk):
                self.store[(model_name, key)] = (z[i], probs[i], occ[i], stats[i])

    def batch(self, model_name: str, keys, y) -> OccBatch:
        rows = [self.store[(model_name, k)] for k in keys]
        z, probs, occ, stats = (np.stack(c) for c in zip(*rows))
        return OccBatch(z, probs, np.asarray(y, dtype=int), meta={"img_stats": stats}, occ=occ)


def batch_items(rows: pd.DataFrame, files: dict) -> tuple[list, str]:
    """(key, image function, marker) per row, and which model the batch needs."""
    items, model_name = [], "base"
    for r in rows.itertuples():
        params = json.loads(r.params) if isinstance(r.params, str) and r.params else {}
        path = files[Path(r.image_path).stem]
        marker = bool(params.get("marker", False))
        if r.family == "acquisition":
            lvl, seed = int(params["level"]), int(params["seed"])
            key = (r.image_path, "acq", lvl, seed, False)
            fn = (lambda p=path, l=lvl, s=seed: acquisition(load_gray(p), l, s))
        else:
            key = (r.image_path, "raw", marker)
            fn = (lambda p=path: load_gray(p))
        if r.family == "spurious":
            model_name = f"q{round(100 * float(params['q'])):02d}"
        items.append((key, fn, marker))
    return items, model_name


def accuracy(b: Batch) -> float:
    return float((b.pred == b.y).mean())


def run_exam(index: pd.DataFrame, manifest_dir, files: dict, models: dict,
             references: dict, calibration: dict, cache: OutputCache, log=print) -> pd.DataFrame:
    """One row per held-out batch. references: model name -> reference OccBatch."""
    out = []
    ref_acc = {name: accuracy(ref) for name, ref in references.items()}
    for i, b in enumerate(index.itertuples()):
        rows = pd.read_csv(Path(manifest_dir) / b.file)
        assert (rows["split_role"] == "heldout").all()
        items, name = batch_items(rows, files)
        cache.fill(name, models[name], items)
        target = cache.batch(name, [k for k, _, _ in items], rows["label"])
        res = detect(references[name], target, labelled_target=target, calibration=calibration)
        acc = accuracy(target)
        out.append({
            "file": b.file, "family": b.family, "severity": b.severity, "draw": int(b.draw),
            "model": name, "n": len(target),
            "true_type": FAMILY_TYPE[b.family], "pred_type": res["shift_type"],
            "shift_detected": bool(res["shift_detected"]), "p_value": res["p_value"],
            "score": float(-np.log10(max(res["p_value"], 1e-300))),
            "true_severity": SEVERITY_RANK[b.severity], "pred_severity": res["severity"],
            "accuracy": acc, "acc_drop": ref_acc[name] - acc,
            "attributes": "; ".join(res["implicated_attributes"]),
            **{f"p_{t}": float(r["p_value"]) for t, r in res["tests"].items()},
        })
        log(f"[{i + 1}/{len(index)}] {b.file}: {res['shift_type']} "
            f"(p {res['p_value']:.2g}, severity {res['severity']:.2f})")
    return pd.DataFrame(out)
