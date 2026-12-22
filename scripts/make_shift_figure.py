# before/after figure for the report: one held-out AP image under each covariate shift
#   python scripts/make_shift_figure.py /kaggle/input/.../lumos-xray
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from lumos_shift.config import REPO_ROOT
from lumos_shift.shifts_covariate import (BLUR, GAMMA, JPEG_Q, NOISE, acquisition, add_noise,
                                          apply_gamma, blur, jpeg)

root = sys.argv[1]
imgs = pd.read_csv(f"{root}/images.csv")
pools = pd.read_csv(REPO_ROOT / "splits/pools.csv")
held = pools.loc[pools.pool == "heldout", "patient_id"]

# first held-out patient that has both an AP and a lateral image
have = imgs[imgs.patient_id.isin(held)].groupby("patient_id").image_index.apply(set)
pid = next(p for p, ks in have.items() if {1, 2} <= ks)


def load(k):
    return np.array(Image.open(f"{root}/images/{pid:03d}_{k}.png").convert("L")) / 255.0


ap, lat = load(1), load(2)
rng = np.random.default_rng(0)
panels = [
    ("original AP", ap),
    (f"gamma {GAMMA[2]}", apply_gamma(ap, GAMMA[2])),
    (f"blur sigma {BLUR[2]}", blur(ap, BLUR[2])),
    (f"noise sigma {NOISE[2]}", add_noise(ap, NOISE[2], rng)),
    (f"jpeg q={JPEG_Q[2]}", jpeg(ap, JPEG_Q[2])),
    ("acquisition mild", acquisition(ap, 0, seed=0)),
    ("acquisition strong", acquisition(ap, 2, seed=0)),
    ("lateral (view shift)", lat),
]

fig, axes = plt.subplots(2, 4, figsize=(12, 7.5))
for ax, (title, im) in zip(axes.flat, panels):
    ax.imshow(im, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
fig.suptitle(f"covariate shifts on held-out patient {pid} (strong level unless noted)")
fig.tight_layout()

out = REPO_ROOT / "docs/figures/covariate_before_after.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=120)
print("saved", out)
