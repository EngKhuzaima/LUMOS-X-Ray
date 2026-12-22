"""Create splits/pools.csv (patient-level, stratified). Owner: Jawad (A).

    python scripts/make_pools.py path/to/lumos_clinical_data.xlsx
"""
import sys

from lumos_shift.config import REPO_ROOT, load_config
from lumos_shift.data import load_metadata, make_pools

cfg = load_config()
meta = load_metadata(sys.argv[1])
pools = make_pools(meta, cfg["split"], cfg["seed"])
out = REPO_ROOT / cfg["paths"]["pools_csv"]
out.parent.mkdir(parents=True, exist_ok=True)
pools.to_csv(out, index=False)
print(pools.groupby(["pool", "role"]).size().to_string())
print("\nclass mix per pool:")
print(pools.groupby("pool")["label"].value_counts(normalize=True).unstack().round(3))
print(f"\nwrote {out}")
