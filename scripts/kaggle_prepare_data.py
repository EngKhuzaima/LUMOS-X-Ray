"""Download the LUMOS X-rays from Zenodo inside a Kaggle notebook and convert
them to small PNGs. Run ONCE (owner: Jawad / Member A).

Why: the X-ray zips are ~12 GB of DICOM. Kaggle's disk is limited, so we
handle one zip at a time: download -> convert every DICOM to a 512-px PNG ->
delete the zip. The result (~300 MB) is saved as the Kaggle Dataset
`lumos-xray` and shared with the team.

Output (in /kaggle/working/lumos-xray/):
    images/<patient_id>_<k>.png   8-bit grayscale, longest side 512 px
    images.csv                    one row per image with DICOM header info
    lumos_clinical_data.xlsx      copied from Zenodo

Usage in a Kaggle notebook (Settings -> Internet ON):
    !pip install -q pydicom pylibjpeg pylibjpeg-libjpeg python-gdcm
    !python scripts/kaggle_prepare_data.py
"""
from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

RECORD = "https://zenodo.org/records/18173664/files"
XRAY_ZIPS = [
    "lumos_x_001_280_dcm.zip",
    "lumos_x_281_540_dcm.zip",
    "lumos_x_541_670_dcm.zip",
    "lumos_x_671_740_dcm.zip",
    "lumos_x_741_670_dcm.zip",  # sic: Zenodo file name (really 741-770)
    "lumos_x_771_780_dcm.zip",
    "lumos_x_781_790_dcm.zip",
    "lumos_x_791_803_dcm.zip",
]
EXTRA_FILES = ["lumos_clinical_data.xlsx", "README.md"]

OUT = Path("/kaggle/working/lumos-xray")
TMP = Path("/tmp/lumos_tmp")  # /tmp does not count against Kaggle's 20 GB output limit
MAX_SIDE = 512

HEADER_TAGS = ["ViewPosition", "PhotometricInterpretation", "Rows", "Columns",
               "BitsStored", "Manufacturer", "SeriesDescription",
               "BodyPartExamined", "PixelSpacing"]


def download(name: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / name
    if path.exists():
        return path
    names = [name]
    if "741_670" in name:  # README says this file may be renamed 741_770
        names.append(name.replace("741_670", "741_770"))
    for candidate in names:
        url = f"{RECORD}/{candidate}?download=1"
        print(f"downloading {candidate} ...", flush=True)
        part = path.with_suffix(".part")
        r = subprocess.run(["wget", "-q", "--tries=5", "-O", str(part), url])
        if r.returncode == 0:
            part.rename(path)  # only complete downloads get the final name
            print(f"downloaded {candidate}", flush=True)
            return path
        part.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {name} from Zenodo")


def to_uint8(ds) -> np.ndarray:
    """DICOM -> 8-bit array. Applies rescale, fixes MONOCHROME1 (inverted
    grayscale) and clips to the 0.5-99.5 percentile window."""
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:  # multi-frame or colour: keep first frame / channel mean
        arr = arr[0] if arr.shape[0] < arr.shape[-1] else arr.mean(axis=-1)
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = 1.0 - arr
    return (arr * 255).round().astype(np.uint8)


def resize(img: np.ndarray, max_side: int = MAX_SIDE) -> Image.Image:
    im = Image.fromarray(img)
    scale = max_side / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)),
                       Image.BILINEAR)
    return im


def patient_and_index(path: Path) -> tuple[int, int]:
    """lumos_x_012_2.dcm -> (12, 2)"""
    m = re.search(r"lumos_x_(\d+)_(\d+)\.dcm$", path.name, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"unexpected file name {path.name}")
    return int(m.group(1)), int(m.group(2))


def convert_zip(zip_path: Path, writer: csv.DictWriter) -> int:
    import pydicom

    work = TMP / "unzip"
    shutil.rmtree(work, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        # skip macOS junk (__MACOSX/, ._ files); files end in .Dcm (any case)
        members = [m for m in z.namelist()
                   if m.lower().endswith(".dcm") and "__MACOSX" not in m
                   and not Path(m).name.startswith("._")]
        z.extractall(work, members=members)
    n = 0
    for dcm in sorted(p for p in work.rglob("*") if p.suffix.lower() == ".dcm"):
        pid, k = patient_and_index(dcm)
        ds = pydicom.dcmread(dcm)
        name = f"{pid:03d}_{k}.png"
        resize(to_uint8(ds)).save(OUT / "images" / name, optimize=True)
        row = {"patient_id": pid, "image_index": k, "image_path": f"images/{name}"}
        for tag in HEADER_TAGS:
            row[tag] = str(getattr(ds, tag, ""))
        writer.writerow(row)
        n += 1
    shutil.rmtree(work, ignore_errors=True)
    return n


def main() -> None:
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    for name in EXTRA_FILES:
        shutil.copy(download(name, TMP), OUT / name)

    fields = ["patient_id", "image_index", "image_path"] + HEADER_TAGS
    total = 0
    with open(OUT / "images.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        # download two zips at a time while converting in order
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=2)
        futures = [pool.submit(download, name, TMP) for name in XRAY_ZIPS]
        for name, fut in zip(XRAY_ZIPS, futures):
            zp = fut.result()
            n = convert_zip(zp, writer)
            zp.unlink()
            total += n
            print(f"{name}: {n} images (total {total} of 1620, "
                  f"{100 * total / 1620:.0f}%)", flush=True)
            if n == 0:
                raise RuntimeError(f"no DICOM files found in {name}")
    print(f"DONE: {total} images in {OUT}. Expected 1620.")
    if total != 1620:
        print("WARNING: image count differs from 1620 - check before using.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
