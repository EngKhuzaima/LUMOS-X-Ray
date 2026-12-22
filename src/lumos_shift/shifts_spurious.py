"""Spurious (shortcut) shift, GOOD-style. Owner: Ammar (C).

Training: a 16x16 corner marker agrees with 'osteoporosis' in q of the images
(q = 0.6 / 0.8 / 0.95). Target: same marker rate, but independent of label.

"Agrees" means: osteoporosis image WITH the marker, or non-osteoporosis image
WITHOUT it. So q = 0.5 is no shortcut and q = 1.0 is a perfect shortcut.

Assignment is exact, not coin-flips: exactly round(q * n) images agree, so the
realised q in the verification table equals the intended q (up to 1/n).

Apply add_marker at the model's input size (224 x 224) so the marker really is
16 x 16 pixels when the network sees it; on the 512-px PNG it would shrink to
about 7 px after resizing.
"""
from __future__ import annotations

import numpy as np

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
OSTEOPOROSIS = 2


def add_marker(image, size: int = 16, corner: str = "top-left", value=None):
    """Copy of `image` with a solid size x size square in one corner.

    image : (H, W) or (H, W, C) array; float in [0, 1] or uint8.
    value : marker intensity; default is white (1.0 for float, 255 for uint8).
    """
    img = np.array(image, copy=True)
    if img.ndim not in (2, 3):
        raise ValueError("image must be (H, W) or (H, W, C)")
    h, w = img.shape[:2]
    if not 0 < size <= min(h, w):
        raise ValueError(f"marker size {size} does not fit a {h}x{w} image")
    if corner not in CORNERS:
        raise ValueError(f"corner must be one of {CORNERS}")
    if value is None:
        value = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else 1.0

    rows = slice(0, size) if corner.startswith("top") else slice(h - size, h)
    cols = slice(0, size) if corner.endswith("left") else slice(w - size, w)
    img[rows, cols] = value
    return img


def assign_markers(labels, q: float, seed: int,
                   keep_rate: float | None = None) -> np.ndarray:
    """Which images get the marker (boolean array, same length as labels).

    Training mode (keep_rate=None): exactly round(q * n) randomly chosen images
    agree with osteoporosis; the rest disagree.
    Target mode (keep_rate given, q unused): exactly round(keep_rate * n)
    images get the marker, chosen at random regardless of label, so the
    marker rate is kept but its link to the label is broken. Pass the
    training batch's marker rate here.
    """
    y = np.asarray(labels)
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if keep_rate is not None and not 0.0 <= keep_rate <= 1.0:
        raise ValueError("keep_rate must be in [0, 1]")
    rng = np.random.default_rng(seed)
    n = len(y)

    if keep_rate is not None:
        marked = np.zeros(n, dtype=bool)
        marked[rng.choice(n, size=round(keep_rate * n), replace=False)] = True
        return marked

    agree = np.zeros(n, dtype=bool)
    agree[rng.choice(n, size=round(q * n), replace=False)] = True
    is_osteo = y == OSTEOPOROSIS
    return np.where(agree, is_osteo, ~is_osteo)


def marker_agreement(labels, has_marker) -> float:
    """Realised q: fraction of images where marker == (label is osteoporosis)."""
    y = np.asarray(labels)
    return float(np.mean(np.asarray(has_marker, dtype=bool) == (y == OSTEOPOROSIS)))
