# T-cov (Jawad): did P(X) move?
# 1) MMD on the embeddings (pca first, 32 dims)
# 2) if we have the images too: KS on simple image stats, so we can say WHAT changed
import numpy as np
from scipy import ndimage, stats as st

from .stats import fit_pca, mmd_test


def image_stats(images):
    # one row per image: brightness, contrast, sharpness, noise
    rows = []
    for img in images:
        img = np.asarray(img, dtype=np.float32)
        lap = ndimage.laplace(img)
        smooth = ndimage.gaussian_filter(img, 1)
        rows.append([img.mean(), img.std(), lap.var(), (img - smooth).std()])
    return np.array(rows)


STAT_NAMES = ["brightness", "contrast", "sharpness", "noise"]


def test_covariate(reference, target, model=None, labelled_target=None, n_perm=200):
    # pca on both samples together. fitting it on the reference alone overfits
    # (80 images, 512 dims) and then MMD fires on every batch, even with no shift
    pca = fit_pca(np.vstack([reference.z, target.z]))
    mmd = mmd_test(pca.transform(reference.z), pca.transform(target.z), n_perm=n_perm)
    p_values = [mmd["p_value"]]
    attributes = []

    # image stats: from the images, or already computed (meta["img_stats"]) for speed
    a, b = _stats_of(reference), _stats_of(target)
    if a is not None and b is not None:
        ps = [st.ks_2samp(a[:, j], b[:, j]).pvalue for j in range(a.shape[1])]
        p_img = min(1.0, min(ps) * len(ps))
        p_values.append(p_img)
        attributes = [name for name, p in zip(STAT_NAMES, ps) if p * len(ps) < 0.05]

    p = min(1.0, min(p_values) * len(p_values))
    if p < 0.05 and not attributes:
        attributes = ["embeddings"]
    return {"p_value": float(p), "statistic": float(mmd["statistic"]), "attributes": attributes,
            "mmd_p": float(mmd["p_value"])}


def _stats_of(batch):
    if batch.meta.get("img_stats") is not None:
        return np.asarray(batch.meta["img_stats"])
    if batch.images is not None:
        return image_stats(batch.images)
    return None


test_covariate.__test__ = False  # so pytest doesn't pick it up
