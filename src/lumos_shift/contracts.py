# shared formats - all three of us use these, change only after we agree
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

N_CLASSES = 3
CLASS_NAMES = ("normal", "osteopenia", "osteoporosis")

POOLS = ("reference", "target", "heldout")
ROLES = ("train", "id_val", "id_test", "ood_val", "ood_test", "heldout")

FAMILIES = ("none", "acquisition", "view", "label", "concept", "spurious")
SHIFT_TYPES = ("none", "covariate", "label", "concept", "spurious", "mixed")
FAMILY_TO_TYPE = {"none": "none", "acquisition": "covariate", "view": "covariate",
                  "label": "label", "concept": "concept", "spurious": "spurious"}

# only these columns can go into a model or detector (DXA columns = leakage)
MODEL_INPUT_COLUMNS = ("patient_id", "image_path", "view", "label")

POOLS_CSV_COLUMNS = ("patient_id", "label", "pool", "role")
MANIFEST_COLUMNS = ("patient_id", "image_path", "view", "label",
                    "split_role", "family", "severity", "params")
NPZ_KEYS = ("z", "probs", "y", "patient_id", "image_id")

TEST_KEYS = ("p_value", "statistic", "attributes")
DETECT_KEYS = ("shift_detected", "p_value", "severity", "implicated_attributes", "shift_type")


@dataclass
class Batch:
    # z = embeddings (n, d), probs = softmax (n, 3), y = labels or None
    # meta is only for evaluation, the detector should not look at it
    z: np.ndarray
    probs: np.ndarray
    y: Optional[np.ndarray] = None
    images: Optional[np.ndarray] = None
    patient_id: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=float)
        self.probs = np.asarray(self.probs, dtype=float)
        n = len(self.z)
        if self.z.ndim != 2:
            raise ValueError("z must be (n, d)")
        if self.probs.shape != (n, N_CLASSES):
            raise ValueError(f"probs must be ({n}, {N_CLASSES})")
        if self.y is not None:
            self.y = np.asarray(self.y, dtype=int)
            if self.y.shape != (n,):
                raise ValueError("y must be (n,)")
        if self.images is not None and len(self.images) != n:
            raise ValueError("images must have n entries")

    def __len__(self):
        return len(self.z)

    @property
    def pred(self):
        return self.probs.argmax(axis=1)

    def subset(self, idx):
        idx = np.asarray(idx)
        pick = lambda a: None if a is None else a[idx]
        return Batch(self.z[idx], self.probs[idx], pick(self.y), pick(self.images),
                     pick(self.patient_id), dict(self.meta))

    @classmethod
    def from_npz(cls, path, meta=None):
        d = np.load(path, allow_pickle=False)
        missing = [k for k in NPZ_KEYS if k not in d.files]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        return cls(z=d["z"], probs=d["probs"], y=d["y"], patient_id=d["patient_id"], meta=meta or {})


def validate_test_output(out):
    missing = [k for k in TEST_KEYS if k not in out]
    if missing:
        raise KeyError(f"test output missing {missing}")
    if not 0 <= float(out["p_value"]) <= 1:
        raise ValueError("p_value must be in [0, 1]")
    if not isinstance(out["attributes"], list):
        raise TypeError("attributes must be a list")
    return out


def validate_detect_output(out):
    missing = [k for k in DETECT_KEYS if k not in out]
    if missing:
        raise KeyError(f"detect() output missing {missing}")
    if out["shift_type"] not in SHIFT_TYPES:
        raise ValueError(f"bad shift_type {out['shift_type']!r}")
    if not 0 <= float(out["p_value"]) <= 1:
        raise ValueError("p_value must be in [0, 1]")
    if not 0 <= float(out["severity"]) <= 1:
        raise ValueError("severity must be in [0, 1]")
    if not isinstance(out["implicated_attributes"], list):
        raise TypeError("implicated_attributes must be a list")
    if bool(out["shift_detected"]) != (out["shift_type"] != "none"):
        raise ValueError("shift_detected doesn't match shift_type")
    return out
