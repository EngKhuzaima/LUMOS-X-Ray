"""T-label and T-concept. Owner: Khuzaima (B).

label: BBSE weights + null over no-shift batches + MMD disambiguation.
concept: only with labelled_target - one-sided binomial test of accuracy.
         without labels return p_value 1.0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from .contracts import N_CLASSES, SHIFT_TYPES, Batch
from .evaluate import (
    detection_auroc,
    mean_std,
    score_vs_accuracy_drop,
    severity_spearman,
    tpr_at_fpr,
    type_macro_f1,
)
from .shifts_label import SEVERITIES, draw_batch
from .stats import bbsd_test, bbse_weights, fit_pca, importance_resample, mmd_test


def _confusion_cond(y_val: np.ndarray, pred_val: np.ndarray, ridge: float = 1e-3) -> float:
    c = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(c, (pred_val, y_val), 1.0)
    c /= max(len(y_val), 1)
    return float(np.linalg.cond(c + ridge * np.eye(N_CLASSES)))


def _bbse_null_fixed_c(reference: Batch, n: int, n_null: int, seed: int,
                       ridge: float = 1e-3) -> np.ndarray:
    """Two-sample frequency bootstrap with fixed C (avoids singular C_b draws)."""
    rng = np.random.default_rng(seed)
    n_ref = len(reference)
    c = np.zeros((N_CLASSES, N_CLASSES))
    np.add.at(c, (reference.pred, reference.y), 1.0)
    c = c / max(n_ref, 1) + ridge * np.eye(N_CLASSES)
    p_src = np.bincount(reference.y, minlength=N_CLASSES) / max(n_ref, 1)
    mu_ref = np.bincount(reference.pred, minlength=N_CLASSES) / max(n_ref, 1)

    stats_out = np.empty(n_null, dtype=float)
    for b in range(n_null):
        idx_r = rng.choice(n_ref, size=n_ref, replace=True)
        idx_t = rng.choice(n_ref, size=n, replace=True)
        mu_r = np.bincount(reference.pred[idx_r], minlength=N_CLASSES) / max(n_ref, 1)
        mu_t = np.bincount(reference.pred[idx_t], minlength=N_CLASSES) / max(n, 1)
        mu_null = np.clip(mu_ref + (mu_t - mu_r), 0.0, None)
        mu_null = mu_null / mu_null.sum() if mu_null.sum() > 0 else mu_ref
        w = np.clip(np.linalg.solve(c, mu_null), 0.0, None)
        q = w * p_src
        q = q / q.sum() if q.sum() > 0 else p_src
        w = np.divide(q, p_src, out=np.ones(N_CLASSES), where=p_src > 0)
        stats_out[b] = float(np.linalg.norm(w - 1.0))
    return stats_out


def test_label(reference: Batch, target: Batch, model=None, labelled_target=None,
               n_null: int = 200, n_perm: int = 200, seed: int = 42,
               alpha: float = 0.05, null_ref: Batch | None = None) -> dict:
    if reference.y is None:
        raise ValueError("reference.y is required for BBSE")

    bbse = bbse_weights(reference.y, reference.pred, target.pred)
    w = bbse["weights"]
    stat = float(np.linalg.norm(w - 1.0))
    cond = _confusion_cond(reference.y, reference.pred)

    n_ref, n_tgt = len(reference), len(target)
    if null_ref is None:
        null_stats = _bbse_null_fixed_c(reference, n_tgt, n_null, seed)
    else:
        rng = np.random.default_rng(seed)
        null_stats = np.empty(n_null, dtype=float)
        for b in range(n_null):
            idx_t = rng.choice(len(null_ref), size=n_tgt, replace=True)
            wb = bbse_weights(reference.y, reference.pred, null_ref.pred[idx_t])["weights"]
            null_stats[b] = float(np.linalg.norm(wb - 1.0))

    p_value = float((1 + (null_stats >= stat).sum()) / (n_null + 1))

    # disambiguation: reweight reference by w and check whether covariate gap disappears
    if p_value < alpha:
        item_w = w[reference.y]
        if item_w.sum() <= 0:
            item_w = np.ones(n_ref, dtype=float)
        z_re = reference.z[importance_resample(n_ref, item_w, seed=seed)]
    else:
        z_re = reference.z
    pca = fit_pca(np.vstack([z_re, target.z]), seed=seed)
    mmd_after = mmd_test(pca.transform(z_re), pca.transform(target.z),
                         n_perm=n_perm, seed=seed)
    covariate_remains = bool(mmd_after["p_value"] < alpha)

    attributes = []
    if p_value < alpha:
        attributes.append("label_prior")
        if not covariate_remains:
            attributes.append(f"osteoporosis {bbse['target_mix'][2]:.2f}")
    if covariate_remains:
        attributes.append("covariate_remains")

    return {
        "p_value": p_value,
        "statistic": stat,
        "attributes": attributes,
        "weights": w.tolist(),
        "target_mix": bbse["target_mix"].tolist(),
        "source_mix": bbse["source_mix"].tolist(),
        "condition_number": cond,
        "covariate_remains": covariate_remains,
        "mmd_after_p": float(mmd_after["p_value"]),
    }


def test_concept(reference: Batch, target: Batch, model=None,
                 labelled_target=None) -> dict:
    if labelled_target is None:
        return {
            "p_value": 1.0,
            "statistic": None,
            "attributes": ["concept shift cannot be ruled out without labels"],
        }
    if reference.y is None:
        raise ValueError("reference.y is required for expected accuracy")

    if isinstance(labelled_target, Batch):
        if labelled_target.y is None:
            raise ValueError("labelled_target.y is missing")
        y_true = labelled_target.y
        pred_tgt = labelled_target.pred
    else:
        y_true = np.asarray(labelled_target, dtype=int)
        pred_tgt = target.pred

    if len(y_true) != len(pred_tgt) or len(y_true) == 0:
        raise ValueError("labelled_target length mismatch or empty")

    bbse = bbse_weights(reference.y, reference.pred, pred_tgt)
    per_class_acc = np.zeros(N_CLASSES, dtype=float)
    for k in range(N_CLASSES):
        mask = reference.y == k
        if mask.any():
            per_class_acc[k] = float((reference.pred[mask] == k).mean())

    # Note: expected_acc is estimated from finite reference data, so the
    # 1-sample binomial p-value can be slightly optimistic on large n.
    expected_acc = float(np.sum(bbse["target_mix"] * per_class_acc))
    n = len(y_true)
    k_correct = int((pred_tgt == y_true).sum())
    observed_acc = k_correct / n
    p_null = float(np.clip(expected_acc, 1e-6, 1.0 - 1e-6))
    p_value = float(st.binomtest(k_correct, n, p=p_null, alternative="less").pvalue)
    drop = float(expected_acc - observed_acc)
    attributes = [f"accuracy drop {drop:.3f}"] if p_value < 0.05 else []

    return {
        "p_value": p_value,
        "statistic": drop,
        "attributes": attributes,
        "expected_acc": expected_acc,
        "observed_acc": observed_acc,
        "n_correct": k_correct,
        "n": n,
    }


def _check_not_heldout(batch: Batch, name: str) -> None:
    if batch.meta.get("pool") == "heldout" or batch.meta.get("role") == "heldout":
        raise PermissionError(f"{name} must not come from heldout pool for baselines")


def _sample_batch(batch: Batch, n: int, rng: np.random.Generator) -> Batch:
    # Sample without replacement (capped at pool size) so duplicate rows don't inflate KS
    idx = rng.choice(len(batch), size=min(n, len(batch)), replace=False)
    return batch.subset(idx)


def _bbse_null(reference: Batch, n: int, n_null: int, seed: int) -> np.ndarray:
    return _bbse_null_fixed_c(reference, n, n_null, seed)


def run_label_concept_baselines(
    id_val: Batch,
    id_test: Batch,
    ood_test: Batch,
    batch_sizes: tuple[int, ...] = (10, 20, 50, 100, 200),
    n_batches: int = 100,
    n_null: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
    label_batches: dict[str, Batch] | None = None,
    concept_batches: dict[str, Batch] | None = None,
    cfg: dict | None = None,
) -> pd.DataFrame:
    """Part C baselines: BBSD vs BBSE detection rate across batch sizes."""
    _check_not_heldout(id_val, "id_val")
    _check_not_heldout(id_test, "id_test")
    _check_not_heldout(ood_test, "ood_test")
    if id_val.y is None:
        raise ValueError("id_val.y is required for BBSE")

    rows = []
    conditions = [("none", "none")]
    conditions += [("label", s) for s in SEVERITIES]
    conditions += [("concept", s) for s in SEVERITIES]

    for n in batch_sizes:
        null_stats = _bbse_null(id_val, int(n), n_null, seed + int(n))
        for fam, sev in conditions:
            rng = np.random.default_rng(seed + 1000 * int(n) + hash((fam, sev)) % 997)
            bbsd_hits, bbse_hits = np.zeros(n_batches), np.zeros(n_batches)
            bbsd_stats, bbse_stats = np.zeros(n_batches), np.zeros(n_batches)

            for b in range(n_batches):
                if fam == "none":
                    tgt = _sample_batch(id_test, int(n), rng)
                elif fam == "label":
                    if label_batches and sev in label_batches:
                        tgt = _sample_batch(label_batches[sev], int(n), rng)
                    else:
                        tgt = draw_batch(ood_test, sev, int(n),
                                         seed=int(rng.integers(10**9)), cfg=cfg)
                else:
                    src = concept_batches[sev] if (concept_batches and sev in concept_batches) else ood_test
                    tgt = _sample_batch(src, int(n), rng)

                res_d = bbsd_test(id_val.probs, tgt.probs)
                bbsd_hits[b] = float(res_d["p_value"] < alpha)
                bbsd_stats[b] = float(res_d["statistic"])

                w = bbse_weights(id_val.y, id_val.pred, tgt.pred)["weights"]
                stat_e = float(np.linalg.norm(w - 1.0))
                p_e = (1 + (null_stats >= stat_e).sum()) / (len(null_stats) + 1)
                bbse_hits[b] = float(p_e < alpha)
                bbse_stats[b] = stat_e

            for det_name, hits, stats_arr in [
                ("BBSD", bbsd_hits, bbsd_stats),
                ("BBSE", bbse_hits, bbse_stats),
            ]:
                # 5-block std estimates repeat-to-repeat spread across the 100 draws
                blocks = np.array_split(hits, min(5, len(hits)))
                block_rates = [blk.mean() for blk in blocks]
                rows.append({
                    "detector": det_name,
                    "family": fam,
                    "severity": sev,
                    "batch_size": int(n),
                    "n_batches": int(n_batches),
                    "detection_rate": float(hits.mean()),
                    "detection_std": float(np.std(block_rates, ddof=1)) if len(block_rates) > 1 else 0.0,
                    "stat_mean": float(stats_arr.mean()),
                    "stat_std": float(stats_arr.std(ddof=1)) if len(stats_arr) > 1 else 0.0,
                })

    return pd.DataFrame(rows)


def plot_baseline_curves(
    df: pd.DataFrame,
    out_path: str | Path,
    title: str = "Label & concept baselines (id_val ref vs id_test / OOD-test)",
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    detectors = ["BBSD", "BBSE"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    styles = [
        ("label", "mild", "-", "o", "label mild"),
        ("label", "medium", "-", "s", "label medium"),
        ("label", "strong", "-", "^", "label strong"),
        ("concept", "mild", ":", "o", "concept mild"),
        ("concept", "medium", ":", "s", "concept medium"),
        ("concept", "strong", ":", "^", "concept strong"),
    ]

    for ax, det in zip(axes, detectors):
        sub_d = df[df["detector"] == det]
        none_df = sub_d[sub_d["family"] == "none"].sort_values("batch_size")
        if not none_df.empty:
            fpr_mean = float(none_df["detection_rate"].mean())
            ax.axhline(fpr_mean, color="black", linestyle="--", linewidth=1.2,
                       label=f"no-shift FPR mean ({fpr_mean:.2f})")
            ax.plot(none_df["batch_size"], none_df["detection_rate"],
                    color="gray", linestyle="--", marker="x", alpha=0.7,
                    label="none (id_test)")

        for fam, sev, ls, mk, lbl in styles:
            s = sub_d[(sub_d["family"] == fam) & (sub_d["severity"] == sev)].sort_values("batch_size")
            if s.empty:
                continue
            ax.errorbar(s["batch_size"], s["detection_rate"], yerr=s["detection_std"],
                        linestyle=ls, marker=mk, capsize=2, label=lbl)

        ax.set_title(f"{det} (alpha = 0.05)")
        ax.set_xlabel("Batch size n (images, sampled with replacement)")
        ax.set_xscale("log")
        ax.set_xticks(sorted(df["batch_size"].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Detection rate (fraction of batches firing)")
    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def summarize_exam_results(per_draw_df: pd.DataFrame,
                           out_dir: str | Path | None = None) -> dict:
    """Part E (P8): compute label & concept tables from per-draw exam records."""
    df = per_draw_df[per_draw_df["family"].isin(["none", "label", "concept"])].copy()
    none_df = df[df["family"] == "none"]
    if none_df.empty:
        raise ValueError("per_draw_df must include 'none' control draws")

    per_draw_rows = []
    summary_rows = []

    for fam in ("label", "concept"):
        fam_df = df[df["family"] == fam]
        if fam_df.empty:
            continue
        draws = sorted(fam_df["draw"].unique())
        aurocs, tprs, type_accs = [], [], []
        for d in draws:
            sub_d = pd.concat([none_df, fam_df[fam_df["draw"] == d]], ignore_index=True)
            y_bin = (sub_d["family"] != "none").astype(int).to_numpy()
            scores = sub_d["score"].to_numpy(dtype=float)
            auroc = detection_auroc(y_bin, scores)
            tpr5 = tpr_at_fpr(y_bin, scores, fpr=0.05)
            d_only = fam_df[fam_df["draw"] == d]
            t_acc = float((d_only["pred_type"] == d_only["true_type"]).mean())
            aurocs.append(auroc)
            tprs.append(tpr5)
            type_accs.append(t_acc)
            per_draw_rows.append({
                "family": fam,
                "draw": int(d),
                "auroc": auroc,
                "tpr_at_5fpr": tpr5,
                "type_acc": t_acc,
            })

        pooled = pd.concat([none_df, fam_df], ignore_index=True)
        y_all = (pooled["family"] != "none").astype(int).to_numpy()
        s_all = pooled["score"].to_numpy(dtype=float)
        spear = severity_spearman(pooled["true_severity_num"], pooled["pred_severity"])
        acc_corr = score_vs_accuracy_drop(s_all, pooled["acc_drop"])
        t_f1 = type_macro_f1(pooled["true_type"], pooled["pred_type"])
        summary_rows.append({
            "family": fam,
            "auroc_mean_std": mean_std(aurocs),
            "tpr_at_5fpr_mean_std": mean_std(tprs),
            "type_acc_mean_std": mean_std(type_accs),
            "pooled_auroc": round(detection_auroc(y_all, s_all), 4),
            "pooled_tpr_at_5fpr": round(tpr_at_fpr(y_all, s_all, fpr=0.05), 4),
            "type_macro_f1": round(t_f1, 4),
            "severity_spearman": round(spear, 4),
            "score_vs_acc_drop": round(acc_corr, 4),
        })

    per_draw_out = pd.DataFrame(per_draw_rows)
    summary_out = pd.DataFrame(summary_rows)
    confusion_out = pd.crosstab(
        df["true_type"], df["pred_type"], rownames=["true_type"], colnames=["pred_type"]
    ).reindex(index=[t for t in SHIFT_TYPES if t in set(df["true_type"])],
              columns=[t for t in SHIFT_TYPES if t in set(df["pred_type"])],
              fill_value=0)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "per_draw_label_concept.csv", index=False)
        per_draw_out.to_csv(out / "per_draw_metrics_label_concept.csv", index=False)
        summary_out.to_csv(out / "summary_label_concept.csv", index=False)
        confusion_out.to_csv(out / "confusion_label_concept.csv")

    return {
        "per_draw": per_draw_out,
        "summary": summary_out,
        "confusion": confusion_out,
    }


def plot_exam_summary(per_draw_df: pd.DataFrame, out_path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = per_draw_df[per_draw_df["family"].isin(["none", "label", "concept"])].copy()
    conf = pd.crosstab(df["true_type"], df["pred_type"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for fam, marker in [("none", "x"), ("label", "o"), ("concept", "^")]:
        sub = df[df["family"] == fam]
        if sub.empty:
            continue
        axes[0].scatter(sub["acc_drop"], sub["score"], marker=marker, s=55,
                        alpha=0.85, label=fam)
    axes[0].set_xlabel("Classifier accuracy drop (ID-val - batch acc)")
    axes[0].set_ylabel("Detector score (1 - p_value)")
    axes[0].set_title("Held-out exam: detector score vs accuracy drop")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    im = axes[1].imshow(conf.to_numpy(), cmap="Blues")
    axes[1].set_xticks(range(len(conf.columns)))
    axes[1].set_xticklabels(conf.columns, rotation=30, ha="right")
    axes[1].set_yticks(range(len(conf.index)))
    axes[1].set_yticklabels(conf.index)
    axes[1].set_xlabel("Predicted shift_type")
    axes[1].set_ylabel("True shift_type")
    axes[1].set_title("Type identification confusion")
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            axes[1].text(j, i, str(int(conf.iloc[i, j])), ha="center", va="center")
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


test_label.__test__ = False
test_concept.__test__ = False
