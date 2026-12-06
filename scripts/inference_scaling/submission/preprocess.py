"""Leaderboard preprocessing: one uint8 RGB 224x224 tensor per CSV row, in order."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

IMAGE_SIZE = (224, 224)
IMAGE_COLUMNS = ("image_path", "filepath", "image", "path", "file_name")
LATITUDE_COLUMNS = ("Latitude", "latitude", "lat")
LONGITUDE_COLUMNS = ("Longitude", "longitude", "lon")
# JPEG draft mode lets libjpeg downscale during decoding (about 4x faster on
# 12 MP photos).  The decoded image stays at least this large before the
# final bicubic resize.  Set to None to decode at full resolution.
DRAFT_SIZE = (448, 448)


def _column(columns, aliases):
    for name in aliases:
        if name in columns:
            return name
    raise KeyError(f"None of {aliases} found in {list(columns)}")


def load_image(path, draft=DRAFT_SIZE):
    with Image.open(path) as raw:
        if draft is not None:
            raw.draft("RGB", draft)
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        pixels = np.asarray(rgb.resize(IMAGE_SIZE, Image.Resampling.BICUBIC))
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def available_cpus():
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    try:  # cgroup v2 quota, e.g. "200000 100000" for two CPUs
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, count)


def prepare_data(csv_path):
    csv_path = Path(csv_path)
    if csv_path.is_dir():
        csv_path = sorted(csv_path.glob("*.csv"))[0]
    table = pd.read_csv(csv_path)
    # Tell model.py how many rows it will see so it can budget extra views.
    os.environ["IMAGE2GPS_ROWS"] = str(len(table))
    names = table[_column(table.columns, IMAGE_COLUMNS)].astype(str)
    paths = [
        Path(name) if Path(name).is_absolute() else csv_path.parent / name
        for name in names
    ]
    with ThreadPoolExecutor(min(8, available_cpus())) as pool:
        images = list(pool.map(load_image, paths))
    if images:
        inputs = torch.from_numpy(np.stack(images))
    else:
        inputs = torch.empty(0, 3, 224, 224, dtype=torch.uint8)
    try:
        latitude = table[_column(table.columns, LATITUDE_COLUMNS)].to_numpy(float)
        longitude = table[_column(table.columns, LONGITUDE_COLUMNS)].to_numpy(float)
        targets = torch.from_numpy(np.stack([latitude, longitude], axis=1))
    except KeyError:
        targets = torch.zeros(len(paths), 2, dtype=torch.float64)
    return inputs, targets
