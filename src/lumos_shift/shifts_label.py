"""Label-prior and concept shifts. Owner: Khuzaima (B).

Concept shift is the ONLY place allowed to read T-score columns, and only to
make new labels (never as a model or detector input).
WHO rule used by LUMOS: 0 normal (T >= -1.0), 1 osteopenia (-2.5 < T < -1.0),
2 osteoporosis (T <= -2.5). Checked: label == WHO(t_value) for all 803 patients.
Cut-offs -2.0 / -1.8 / -1.5 change 11.7% / 16.8% / 23.9% of labels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT, load_config
from .contracts import MANIFEST_COLUMNS, N_CLASSES, NPZ_KEYS, Batch
from .data import dxa_columns, load_metadata
from .stats import fit_pca, mmd_test, total_variation

SEVERITIES = ("mild", "medium", "strong")
DEFAULT_LABEL_MIXES = (
    [0.25, 0.30, 0.45],
    [0.15, 0.25, 0.60],
    [0.05, 0.15, 0.80],
)
DEFAULT_CONCEPT_CUTOFFS = (-2.0, -1.8, -1.5)


def who_label(t_score, osteoporosis_cutoff: float = -2.5,
              osteopenia_cutoff: float = -1.0) -> np.ndarray:
    t = np.asarray(t_score, dtype=float)
    return np.where(t <= osteoporosis_cutoff, 2,
                    np.where(t < osteopenia_cutoff, 1, 0))


def class_probs(labels) -> np.ndarray:
    y = np.asarray(labels, dtype=int)
    if len(y) == 0:
        return np.zeros(N_CLASSES, dtype=float)
    return np.bincount(y, minlength=N_CLASSES) / len(y)


def resample_class_mix(labels, mix, n: int, seed: int) -> np.ndarray:
    """Indices (with replacement) so the batch has the given class mix."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(mix, dtype=float)
    if p.shape != (N_CLASSES,) or p.sum() <= 0 or (p < 0).any():
        raise ValueError(f"mix must be {N_CLASSES} non-negative values summing > 0")
    p = p / p.sum()

    raw = p * n
    counts = np.floor(raw).astype(int)
    rem = int(n - counts.sum())
    if rem > 0:
        order = np.argsort(-(raw - counts), kind="stable")
        for k in order[:rem]:
            counts[k] += 1

    rng = np.random.default_rng(seed)
    parts = []
    for k, count in enumerate(counts):
        if count == 0:
            continue
        pool_idx = np.where(y == k)[0]
        if len(pool_idx) == 0:
            raise ValueError(f"no samples available for class {k}")
        parts.append(rng.choice(pool_idx, size=int(count), replace=True))

    if not parts:
        return np.empty(0, dtype=int)
    idx = np.concatenate(parts)
    return idx[rng.permutation(len(idx))]


def _resolve_mix(severity: str | int, cfg: dict | None = None) -> tuple[str, list[float]]:
    mixes = cfg["shifts"]["label"]["mix"] if cfg else DEFAULT_LABEL_MIXES
    if isinstance(severity, int):
        return SEVERITIES[severity], list(mixes[severity])
    if severity not in SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}")
    return severity, list(mixes[SEVERITIES.index(severity)])


def draw_batch(data, severity: str | int, n: int, seed: int = 42,
               cfg: dict | None = None):
    """Draw a label-shifted batch of n items with replacement."""
    _, mix = _resolve_mix(severity, cfg)
    labels = data.y if isinstance(data, Batch) else data["label"].to_numpy()
    idx = resample_class_mix(labels, mix, n=n, seed=seed)
    return data.subset(idx) if isinstance(data, Batch) else data.iloc[idx].reset_index(drop=True)


def build_label_manifests(target_df: pd.DataFrame, out_dir: str | Path,
                          cfg: dict | None = None, n: int | None = None,
                          seed: int = 42) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_draw = int(n if n is not None else len(target_df))
    written = {}
    for sev in SEVERITIES:
        _, mix = _resolve_mix(sev, cfg)
        sampled = draw_batch(target_df, sev, n=n_draw, seed=seed, cfg=cfg).copy()
        sampled["family"] = "label"
        sampled["severity"] = sev
        sampled["params"] = json.dumps({
            "seed": int(seed),
            "mix": [float(x) for x in mix],
            "with_replacement": True,
            "pool_size": int(len(target_df)),
        })
        manifest = sampled[list(MANIFEST_COLUMNS)]
        if dxa_columns(manifest):
            raise AssertionError("DXA columns leaked into label manifest")
        path = out / f"label_{sev}.csv"
        manifest.to_csv(path, index=False)
        written[sev] = path
    return written


def relabel_concept(df: pd.DataFrame, meta_or_xlsx: pd.DataFrame | str | Path,
                    cutoff: float) -> tuple[np.ndarray, dict]:
    """Only function allowed to read T-score (t_value) to make concept-shift labels."""
    meta = (load_metadata(meta_or_xlsx)
            if isinstance(meta_or_xlsx, (str, Path)) else meta_or_xlsx)
    if "t_value" not in meta.columns:
        raise KeyError("metadata is missing 't_value' column")
    t_map = meta.drop_duplicates("patient_id").set_index("patient_id")["t_value"]
    t_vals = df["patient_id"].map(t_map)
    if t_vals.isna().any():
        missing = df.loc[t_vals.isna(), "patient_id"].unique().tolist()
        raise KeyError(f"missing t_value for patients {missing[:5]}")

    orig = df["label"].to_numpy(dtype=int)
    default_who = who_label(t_vals.to_numpy(dtype=float), osteoporosis_cutoff=-2.5)
    n_mismatch = int((default_who != orig).sum())
    new_labels = who_label(t_vals.to_numpy(dtype=float), osteoporosis_cutoff=float(cutoff))
    pct_changed = 100.0 * float(np.mean(new_labels != orig))
    return new_labels, {
        "cutoff": float(cutoff),
        "pct_changed": pct_changed,
        "n_mismatch_default": n_mismatch,
    }


def build_concept_manifests(target_df: pd.DataFrame,
                            meta_or_xlsx: pd.DataFrame | str | Path,
                            out_dir: str | Path,
                            cfg: dict | None = None) -> tuple[dict[str, Path], list[dict]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cutoffs = (cfg["shifts"]["concept"]["osteoporosis_cutoff"]
               if cfg else DEFAULT_CONCEPT_CUTOFFS)
    written = {}
    infos = []
    for sev_name, cutoff in zip(SEVERITIES, cutoffs):
        new_y, info = relabel_concept(target_df, meta_or_xlsx, cutoff)
        df = target_df.copy()
        df["label"] = new_y
        df["family"] = "concept"
        df["severity"] = f"{info['pct_changed']:.1f}%"
        df["params"] = json.dumps({
            "cutoff": float(cutoff),
            "level": sev_name,
            "pct_changed": round(info["pct_changed"], 2),
        })
        manifest = df[list(MANIFEST_COLUMNS)]
        if dxa_columns(manifest):
            raise AssertionError("DXA columns leaked into concept manifest")
        path = out / f"concept_{sev_name}.csv"
        manifest.to_csv(path, index=False)
        written[sev_name] = path
        infos.append({"level": sev_name, **info})
    return written, infos


def verify_label_shift(ref_train_y: np.ndarray, id_test: Batch,
                       ood_before: Batch, ood_after: Batch,
                       severity: str, n_perm: int = 500,
                       seed: int = 42) -> dict:
    p_train = class_probs(ref_train_y)
    p_before = class_probs(ood_before.y)
    p_after = class_probs(ood_after.y)
    pca = fit_pca(np.vstack([id_test.z, ood_after.z]), seed=seed)
    mmd = mmd_test(pca.transform(id_test.z), pca.transform(ood_after.z),
                   n_perm=n_perm, seed=seed)
    return {
        "family": "label",
        "severity": severity,
        "p_train": np.round(p_train, 3).tolist(),
        "p_target_before": np.round(p_before, 3).tolist(),
        "p_target_after": np.round(p_after, 3).tolist(),
        "tv_from_train": round(total_variation(p_train, p_after), 4),
        "mmd_p": round(mmd["p_value"], 4),
        "id_test_acc": round(float(np.mean(id_test.pred == id_test.y)), 4),
        "ood_test_acc": round(float(np.mean(ood_after.pred == ood_after.y)), 4),
        "n_id_test": len(id_test),
        "n_ood_after": len(ood_after),
        "sampled_with_replacement": len(ood_after) > len(ood_before),
    }


def verify_concept_shift(id_test: Batch, ood_base: Batch,
                         new_labels: np.ndarray, info: dict,
                         n_perm: int = 500, seed: int = 42) -> dict:
    p_new = class_probs(new_labels)
    pca = fit_pca(np.vstack([id_test.z, ood_base.z]), seed=seed)
    mmd = mmd_test(pca.transform(id_test.z), pca.transform(ood_base.z),
                   n_perm=n_perm, seed=seed)
    return {
        "family": "concept",
        "cutoff": info["cutoff"],
        "pct_changed": round(info["pct_changed"], 2),
        "n_mismatch_default": info["n_mismatch_default"],
        "p_target_new": np.round(p_new, 3).tolist(),
        "mmd_p": round(mmd["p_value"], 4),
        "id_test_acc": round(float(np.mean(id_test.pred == id_test.y)), 4),
        "ood_test_acc": round(float(np.mean(ood_base.pred == new_labels)), 4),
    }


def _batch_for_indices(npz_path: Path, idx: np.ndarray) -> Batch:
    d = np.load(npz_path, allow_pickle=False)
    for k in NPZ_KEYS:
        if k not in d.files:
            raise KeyError(f"{npz_path} missing {k}")
    return Batch(z=d["z"][idx], probs=d["probs"][idx], y=d["y"][idx],
                 patient_id=d["patient_id"][idx])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=None)
    ap.add_argument("--clinical-xlsx", required=True)
    ap.add_argument("--manifests-dir", default=None)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    cfg = load_config()
    seed = int(cfg["seed"])
    art = Path(args.artifacts or cfg["paths"]["artifacts"])
    man_dir = Path(args.manifests_dir or (REPO_ROOT / cfg["paths"]["manifests"]))

    ref_meta = pd.read_csv(art / "reference_manifest.csv")
    tgt_meta = pd.read_csv(art / "target_manifest.csv")

    train_idx = ref_meta.index[(ref_meta["view"] == "AP") & (ref_meta["split_role"] == "train")].to_numpy()
    id_test_idx = ref_meta.index[(ref_meta["view"] == "AP") & (ref_meta["split_role"] == "id_test")].to_numpy()
    ood_test_idx = tgt_meta.index[(tgt_meta["view"] == "AP") & (tgt_meta["split_role"] == "ood_test")].to_numpy()

    ref_train = _batch_for_indices(art / "reference.npz", train_idx)
    id_test = _batch_for_indices(art / "reference.npz", id_test_idx)
    ood_test = _batch_for_indices(art / "target.npz", ood_test_idx)
    tgt_ap = tgt_meta.iloc[ood_test_idx].reset_index(drop=True)

    build_label_manifests(tgt_ap, man_dir, cfg=cfg, n=args.n, seed=seed)
    _, concept_infos = build_concept_manifests(tgt_ap, args.clinical_xlsx, man_dir, cfg=cfg)

    rows = []
    for sev in SEVERITIES:
        ood_shifted = draw_batch(ood_test, sev, n=args.n, seed=seed, cfg=cfg)
        rows.append(verify_label_shift(ref_train.y, id_test, ood_test, ood_shifted,
                                       sev, n_perm=cfg["detection"]["n_permutations"], seed=seed))
    for info in concept_infos:
        new_y, _ = relabel_concept(tgt_ap, args.clinical_xlsx, info["cutoff"])
        rows.append(verify_concept_shift(id_test, ood_test, new_y, info,
                                         n_perm=cfg["detection"]["n_permutations"], seed=seed))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(man_dir / "verification_label_concept.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
