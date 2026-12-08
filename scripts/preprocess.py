import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
Image.MAX_IMAGE_PIXELS = 160_000_000

IMAGE_SIZE = (224, 224)
PANORAMA_SIZES = {(7776, 3888), (15520, 7760)}
PORTRAIT_SIZE = (240, 320)
YAW_ANGLES = tuple(i * 22.5 for i in range(16))
PITCH_ANGLES = (-15, 0, 15)
HORIZONTAL_FOV = 53
COLUMNS = ("contributor", "image_path", "image_type", "latitude", "longitude")


@dataclass(frozen=True)
class Sample:
    contributor: str
    image_path: Path
    image_type: str
    latitude: float
    longitude: float


def load_samples(manifest: Path) -> list[Sample]:
    manifest = Path(manifest).resolve()
    samples = []
    seen_paths = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if any(header.count(name) != 1 for name in COLUMNS):
            raise ValueError(
                f"Manifest must include each column once: {', '.join(COLUMNS)}"
            )
        for row in reader:
            location = f"{manifest.name}, line {reader.line_num}"
            if None in row or any(not (row[key] or "").strip() for key in COLUMNS):
                raise ValueError(f"{location}: missing field or unexpected extra value")
            contributor, filename, image_type, lat, lon = (
                row[key].strip() for key in COLUMNS
            )
            if image_type not in {"panorama", "photo"}:
                raise ValueError(f"{location}: image_type must be panorama or photo")
            path = (manifest.parent / filename).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"{location}: {path}")
            if path in seen_paths:
                raise ValueError(f"{location}: duplicate image path {path}")
            try:
                latitude, longitude = float(lat), float(lon)
            except ValueError as error:
                raise ValueError(
                    f"{location}: invalid GPS coordinates {lat}, {lon}"
                ) from error
            if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
                raise ValueError(f"{location}: invalid GPS coordinates {lat}, {lon}")
            samples.append(Sample(contributor, path, image_type, latitude, longitude))
            seen_paths.add(path)
    if len({sample.contributor.casefold() for sample in samples}) != 3:
        raise ValueError("Training requires exactly three contributors in the manifest")
    return samples


def view_count(sample: Sample) -> int:
    return len(YAW_ANGLES) * len(PITCH_ANGLES) if sample.image_type == "panorama" else 1


@lru_cache(maxsize=2)
def _projection_maps(
    source_size: tuple[int, int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    width, height = PORTRAIT_SIZE
    half_width = np.tan(np.deg2rad(HORIZONTAL_FOV) / 2)
    half_height = half_width * height / width
    plane_x = (2 * (np.arange(width) + 0.5) / width - 1) * half_width
    plane_y = (1 - 2 * (np.arange(height) + 0.5) / height) * half_height
    x, y = np.meshgrid(plane_x, plane_y)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)

    source_width, source_height = source_size
    maps = []
    for yaw in np.deg2rad(YAW_ANGLES):
        cy, sy = np.cos(yaw), np.sin(yaw)
        yaw_rotation = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        for pitch in np.deg2rad(PITCH_ANGLES):
            cp, sp = np.cos(pitch), np.sin(pitch)
            pitch_rotation = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
            dx, dy, dz = np.moveaxis(rays @ (yaw_rotation @ pitch_rotation).T, -1, 0)
            longitude = np.arctan2(dx, dz)
            latitude = np.arctan2(dy, np.hypot(dx, dz))
            u = ((longitude / (2 * np.pi) + 0.5) * source_width - 0.5) % source_width
            v = np.clip(
                (0.5 - latitude / np.pi) * source_height - 0.5, 0, source_height - 1
            )
            maps.append((u.astype(np.float32), v.astype(np.float32)))
    return maps


def _sample_bilinear(pixels: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    height, width = pixels.shape[:2]
    uf, vf = np.floor(u), np.floor(v)
    # The horizontal seam wraps, while the poles use the nearest image row.
    left = uf.astype(np.int32) % width
    right = (left + 1) % width
    top = vf.astype(np.int32)
    bottom = np.minimum(top + 1, height - 1)
    wx, wy = (u - uf)[..., None], (v - vf)[..., None]
    upper = pixels[top, left] * (1 - wx) + pixels[top, right] * wx
    lower = pixels[bottom, left] * (1 - wx) + pixels[bottom, right] * wx
    return np.rint(upper * (1 - wy) + lower * wy).clip(0, 255).astype(np.uint8)


def _views(
    sample: Sample,
    view_paths: Sequence[Path] | None = None,
    view_indices: Sequence[int] | None = None,
) -> Iterator[np.ndarray]:
    if view_paths is not None:
        for path in view_paths:
            with Image.open(path) as raw:
                rgb = ImageOps.exif_transpose(raw).convert("RGB")
                yield np.asarray(rgb.resize(IMAGE_SIZE, Image.Resampling.BICUBIC))
        return
    with Image.open(sample.image_path) as raw:
        if sample.image_type == "photo":
            if view_indices is not None and 0 not in view_indices:
                return
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            yield np.asarray(rgb.resize(IMAGE_SIZE, Image.Resampling.BICUBIC))
            return
        if raw.size not in PANORAMA_SIZES or raw.getexif().get(274, 1) != 1:
            raise ValueError(
                f"Expected a supported upright panorama: {sample.image_path}"
            )
        width, height = raw.size
        raw.draft("RGB", (width // 8, height // 8))
        pixels = np.asarray(raw.convert("RGB"))
    selected = None if view_indices is None else set(view_indices)
    for index, (u, v) in enumerate(_projection_maps((pixels.shape[1], pixels.shape[0]))):
        if selected is not None and index not in selected:
            continue
        portrait = Image.fromarray(_sample_bilinear(pixels, u, v))
        yield np.asarray(portrait.resize(IMAGE_SIZE, Image.Resampling.BICUBIC))


def _batch(images, coordinates) -> tuple[torch.Tensor, torch.Tensor]:
    chw = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))
    return torch.from_numpy(chw), torch.tensor(coordinates, dtype=torch.float64)


def training_batches(
    samples: Sequence[Sample],
    batch_size: int,
    view_paths: dict[Path, Sequence[Path]] | None = None,
    view_indices: dict[Path, Sequence[int]] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    images, coordinates = [], []
    for sample in samples:
        for view in _views(
            sample,
            (view_paths or {}).get(sample.image_path),
            (view_indices or {}).get(sample.image_path),
        ):
            images.append(view)
            coordinates.append((sample.latitude, sample.longitude))
            if len(images) == batch_size:
                yield _batch(images, coordinates)
                images, coordinates = [], []
    if images:
        yield _batch(images, coordinates)
