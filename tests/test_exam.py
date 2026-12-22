"""Part E runner: batch rebuilding, model choice, caching and the summary metrics."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lumos_shift.config import load_config
from lumos_shift.evaluate import batch_metrics, summarize
from lumos_shift.exam import FAMILY_TYPE, OutputCache, batch_items


def _rows(family, params, n=3):
    return pd.DataFrame({"image_path": [f"images/{i}_1.png" for i in range(n)],
                         "family": family, "params": [json.dumps(p) for p in params][:n]})


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(0)
    out = {}
    for i in range(3):
        p = tmp_path / f"{i}_1.png"
        Image.fromarray(rng.integers(0, 255, (40, 40), dtype=np.uint8)).save(p)
        out[p.stem] = p
    return out


def test_batch_items_picks_model_and_keys(files):
    items, name = batch_items(_rows("spurious", [{"q": 0.95, "marker": m} for m in (1, 0, 1)]), files)
    assert name == "q95" and [m for _, _, m in items] == [True, False, True]
    items, name = batch_items(_rows("acquisition", [{"level": 2, "seed": s} for s in (1, 2, 3)]), files)
    assert name == "base" and items[0][0][1] == "acq"
    a, b = items[0][1](), items[0][1]()
    assert np.array_equal(a, b)                      # same seed -> same noisy image
    items, name = batch_items(_rows("none", [{}] * 3), files)
    assert name == "base" and items[0][0] == ("images/0_1.png", "raw", False)


def test_cache_computes_each_image_once(files):
    torch = pytest.importorskip("torch")
    from lumos_shift.model import build_model

    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    cache = OutputCache(load_config(), image_size=32, grid=2)
    items, _ = batch_items(_rows("none", [{}] * 3), files)
    cache.fill("base", model, items + items)
    assert len(cache.store) == 3
    b = cache.batch("base", [k for k, _, _ in items], [0, 1, 2])
    assert b.z.shape == (3, 512) and b.occ.shape == (3, 4, 3)
    assert b.meta["img_stats"].shape == (3, 4)


def _results(rng, good=True):
    rows = []
    for d in range(5):
        for fam, sev in [("none", "none")] + [(f, s) for f in FAMILY_TYPE if f != "none"
                                              for s in ("mild", "strong")]:
            shifted = fam != "none"
            score = (3 + (sev == "strong") if shifted else 0.5) if good else rng.uniform(0, 3)
            rows.append({"draw": d, "family": fam, "true_type": FAMILY_TYPE[fam],
                         "pred_type": FAMILY_TYPE[fam] if good else "none",
                         "score": score + rng.normal(0, 0.1),
                         "true_severity": {"none": 0, "mild": 1, "strong": 2}[sev],
                         "pred_severity": score / 5, "acc_drop": score / 10})
    return pd.DataFrame(rows)


def test_summary_on_a_perfect_detector():
    rng = np.random.default_rng(0)
    m = batch_metrics(_results(rng))
    assert m["auroc"] == 1.0 and m["tpr_at_5fpr"] == 1.0 and m["type_macro_f1"] == 1.0
    assert m["severity_spearman"] > 0.8 and m["score_vs_acc_drop"] > 0.8
    per_draw, table = summarize(_results(rng))
    assert len(per_draw) == 5 and "±" in table.iloc[0, 0]


def test_mixed_is_not_counted_as_a_missing_class():
    rng = np.random.default_rng(1)
    df = _results(rng)
    df.loc[0, "pred_type"] = "mixed"                  # one 'none' batch called mixed
    assert batch_metrics(df)["type_macro_f1"] > 0.9
