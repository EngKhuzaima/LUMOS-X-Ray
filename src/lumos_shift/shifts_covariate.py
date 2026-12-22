# covariate shifts - acquisition (new scanner) and view (AP -> lateral)
# images are float 0-1, level 0 = mild, 1 = medium, 2 = strong
import io

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

# same values as config.yaml
GAMMA = [0.85, 0.7, 0.5]     # <1 = brighter
NOISE = [0.02, 0.05, 0.10]
BLUR = [0.5, 1.0, 2.0]
JPEG_Q = [60, 30, 10]
LATERAL_FRAC = [0.25, 0.5, 1.0]


def apply_gamma(img, gamma):
    return img ** gamma


def add_noise(img, sigma, rng):
    noisy = img + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 1)


def blur(img, sigma):
    return gaussian_filter(img, sigma=sigma)


def jpeg(img, quality):
    # save to jpeg in memory then load back, thats the compression loss
    buf = io.BytesIO()
    Image.fromarray((img * 255).astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf)) / 255.0


def acquisition(image, level, seed):
    rng = np.random.default_rng(seed)
    img = np.clip(np.array(image, dtype=np.float32), 0, 1)
    img = apply_gamma(img, GAMMA[level])
    img = blur(img, BLUR[level])
    img = add_noise(img, NOISE[level], rng)   # noise after blur otherwise blur removes it
    img = jpeg(img, JPEG_Q[level])
    return img.astype(np.float32)


def view_mix(ap_rows, lateral_rows, lateral_frac, n, seed):
    # n images, some of them lateral instead of AP. rows = images table rows
    n_lat = int(round(n * lateral_frac))
    lat = lateral_rows.sample(n_lat, replace=n_lat > len(lateral_rows), random_state=seed)
    ap = ap_rows.sample(n - n_lat, replace=(n - n_lat) > len(ap_rows), random_state=seed)
    batch = pd.concat([ap, lat]).sample(frac=1, random_state=seed)   # shuffle
    return batch.reset_index(drop=True)
