# makes the part E batch manifests from the held-out pool
# run on kaggle (needs images.csv from lumos-data-prep):
#   python scripts/make_eval_batches.py /kaggle/input/.../lumos-xray
import sys

import pandas as pd

from lumos_shift.config import REPO_ROOT
from lumos_shift.data import load_metadata
from lumos_shift.eval_batches import build_all

root = sys.argv[1]
meta = load_metadata(f"{root}/lumos_clinical_data.xlsx")
imgs = pd.read_csv(f"{root}/images.csv")
imgs["view"] = imgs.image_index.map({1: "AP", 2: "lateral"})   # _3/_4 dropped
imgs = imgs.dropna(subset=["view"]).merge(meta[["patient_id", "label"]], on="patient_id")
pools = pd.read_csv(REPO_ROOT / "splits/pools.csv")

idx = build_all(imgs, pools, meta, REPO_ROOT / "manifests/eval")
print(idx.groupby(["family", "severity"]).size())
