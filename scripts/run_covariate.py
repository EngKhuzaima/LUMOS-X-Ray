# part C for covariate (Jawad): T-cov + baselines on the real embeddings
#   python scripts/run_covariate.py <lumos-artifacts dir> <lumos-xray dir> <out dir>
#
# reference = id_val AP, everything else comes from id_test (same pool), so the
# gap between reference and target pool (mmd p=0.002 in Khuzaima's run) doesn't
# show up as a false shift here.
#   none        - id_test AP as it is
#   acquisition - id_test AP after acquisition() (mild=0, strong=2), new embeddings from model.pt
#   view        - id_test with 25% / 100% lateral images
# n > pool size: drawn with replacement, but tests only see each image once (n_eff)
# pca is fit on reference + batch together (fit on reference only -> MMD always fires)
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats as st

from lumos_shift.config import load_config
from lumos_shift.contracts import Batch
from lumos_shift.embed import extract
from lumos_shift.model import build_model
from lumos_shift.shifts_covariate import LATERAL_FRAC, acquisition
from lumos_shift.stats import bbsd_test, classifier_test, fit_pca, ks_test
from lumos_shift.tests_covariate import STAT_NAMES, image_stats, test_covariate

art, xray, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
fast = "--fast" in sys.argv          # quick check: fewer batches
out.mkdir(parents=True, exist_ok=True)
cfg = load_config()
SIZES = cfg["detection"]["batch_sizes"]
N_BATCH = 10 if fast else cfg["detection"]["n_batches_per_point"]
N_PERM = 50 if fast else 200
ALPHA = cfg["detection"]["alpha"]

d = np.load(art / "reference.npz")
man = pd.read_csv(art / "reference_manifest.csv")
man["path"] = [str(xray / "images" / f"{i}.png") for i in man.image_id]


def load_img(p):
    return np.array(Image.open(p).convert("L"), dtype=np.float32) / 255.0


def pool(role, view):
    idx = man.index[(man.split_role == role) & (man.view == view)].to_numpy()
    rows = man.loc[idx].reset_index(drop=True)
    stats = image_stats([load_img(p) for p in rows.path])
    return {"z": d["z"][idx], "probs": d["probs"][idx], "y": d["y"][idx], "stats": stats, "rows": rows}


t0 = time.time()
ref = pool("id_val", "AP")
ap = pool("id_test", "AP")
lat = pool("id_test", "lateral")
print(f"id_val AP {len(ref['y'])}, id_test AP {len(ap['y'])}, id_test lateral {len(lat['y'])}")

# acquisition: shift every id_test AP image once (seed = row), then re-embed
import torch
model = build_model(pretrained=False)
model.load_state_dict(torch.load(art / "model.pt", map_location="cpu", weights_only=True))
model.eval()
acq = {}
for level, name in [(0, "mild"), (2, "strong")]:
    folder = Path(f"/tmp/acq_{name}")
    folder.mkdir(exist_ok=True)
    paths, imgs = [], []
    for i, p in enumerate(ap["rows"].path):
        im = acquisition(load_img(p), level, seed=i)
        imgs.append(im)
        q = folder / Path(p).name
        Image.fromarray((im * 255).round().astype(np.uint8)).save(q)
        paths.append(q)
    z, probs = extract(model, paths, image_size=cfg["model"]["image_size"])
    acq[name] = {"z": z, "probs": probs, "y": ap["y"], "stats": image_stats(imgs)}
    print(f"acquisition {name}: re-embedded {len(paths)} images ({time.time() - t0:.0f}s)")


def draw(src, n, rng):
    # indices into src, with replacement only when n is bigger than the pool
    return rng.choice(len(src["y"]), size=n, replace=n > len(src["y"]))


def make_batch(family, sev, n, rng):
    if family == "none":
        parts = [(ap, draw(ap, n, rng))]
    elif family == "acquisition":
        parts = [(acq[sev], draw(acq[sev], n, rng))]
    else:
        n_lat = int(round(n * LATERAL_FRAC[0 if sev == "mild" else 2]))
        parts = [(ap, draw(ap, n - n_lat, rng)), (lat, draw(lat, n_lat, rng))]
    z, probs, s = [], [], []
    for src, idx in parts:
        idx = np.unique(idx)          # each image once
        z.append(src["z"][idx]); probs.append(src["probs"][idx]); s.append(src["stats"][idx])
    return Batch(np.vstack(z), np.vstack(probs), meta={"img_stats": np.vstack(s)})


reference = Batch(ref["z"], ref["probs"], meta={"img_stats": ref["stats"]})

families = [("none", "none"), ("acquisition", "mild"), ("acquisition", "strong"),
            ("view", "mild"), ("view", "strong")]
rows = []
for family, sev in families:
    for n in SIZES:
        rng = np.random.default_rng(1000 * SIZES.index(n) + 7)
        hits = {k: 0 for k in ["T-cov", "MMD", "KS-PCA", "C2ST", "BBSD"]}
        n_eff = []
        for b in range(N_BATCH):
            tgt = make_batch(family, sev, n, rng)
            n_eff.append(len(tgt))
            tc = test_covariate(reference, tgt, n_perm=N_PERM)
            pca = fit_pca(np.vstack([ref["z"], tgt.z]))     # same pooled pca as T-cov
            zr, zt = pca.transform(ref["z"]), pca.transform(tgt.z)
            hits["T-cov"] += tc["p_value"] < ALPHA
            hits["MMD"] += tc["mmd_p"] < ALPHA
            hits["KS-PCA"] += ks_test(zr, zt)["p_value"] < ALPHA
            hits["C2ST"] += classifier_test(zr, zt, seed=b)["p_value"] < ALPHA
            hits["BBSD"] += bbsd_test(ref["probs"], tgt.probs)["p_value"] < ALPHA
        for det, h in hits.items():
            rows.append({"detector": det, "family": family, "severity": sev, "batch_size": n,
                         "n_eff": round(float(np.mean(n_eff)), 1), "detection_rate": h / N_BATCH})
        print(f"{family:12s} {sev:6s} n={n:3d}  " +
              "  ".join(f"{k} {v / N_BATCH:.2f}" for k, v in hits.items()) + f"  ({time.time() - t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(out / "covariate_baselines.csv", index=False)
print(res.pivot_table(index=["detector", "family", "severity"], columns="batch_size",
                      values="detection_rate").round(2).to_string())

# verification table: what the shift did on the whole id_test pool
ver = []
acc0 = float((ap["probs"].argmax(1) == ap["y"]).mean())
for family, sev in families:
    if family == "none":
        src = ap
    elif family == "acquisition":
        src = acq[sev]
    else:
        n = min(len(ap["y"]), len(lat["y"]))       # 81 AP but only 80 lateral
        n_lat = int(round(n * LATERAL_FRAC[0 if sev == "mild" else 2]))
        pick = np.random.default_rng(0).choice(len(lat["y"]), n_lat, replace=False)
        keep = np.random.default_rng(1).choice(len(ap["y"]), n - n_lat, replace=False)
        src = {k: np.concatenate([ap[k][keep], lat[k][pick]]) for k in ["z", "probs", "y", "stats"]}
    tc = test_covariate(reference, Batch(src["z"], src["probs"], meta={"img_stats": src["stats"]}),
                        n_perm=500)
    ks_p = [st.ks_2samp(ref["stats"][:, j], src["stats"][:, j]).pvalue for j in range(4)]
    row = {"family": family, "severity": sev, "n": len(src["y"]),
           "id_test_acc": round(acc0, 3),
           "acc_after": round(float((src["probs"].argmax(1) == src["y"]).mean()), 3),
           "mmd_p": tc["mmd_p"], "tcov_p": round(tc["p_value"], 4),
           "attributes": ",".join(tc["attributes"])}
    for name, j in zip(STAT_NAMES, range(4)):
        row[f"{name}_mean"] = round(float(src["stats"][:, j].mean()), 4)
        row[f"{name}_ks_p"] = round(float(ks_p[j]), 4)
    ver.append(row)
ver = pd.DataFrame(ver)
ver.to_csv(out / "verification_covariate.csv", index=False)
print(ver[["family", "severity", "n", "id_test_acc", "acc_after", "mmd_p", "tcov_p", "attributes"]].to_string())

# plot: detection rate vs batch size, one panel per shift
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
for ax, (family, sev) in zip(axes, families):
    sub = res[(res.family == family) & (res.severity == sev)]
    for det, g in sub.groupby("detector"):
        ax.plot(g.batch_size, g.detection_rate, marker="o", label=det)
    ax.axhline(ALPHA, color="grey", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_title("no shift (false alarms)" if family == "none" else f"{family} {sev}")
    ax.set_xlabel("batch size n")
axes[0].set_ylabel("detection rate")
axes[-1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "covariate_detection.png", dpi=120)
print(f"done in {time.time() - t0:.0f}s")
