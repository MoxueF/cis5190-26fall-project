"""Split sources and score one 224px query per validation source."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import median

import numpy as np
import torch
from PIL import Image, ImageOps

from scripts.model import Model
from scripts.preprocess import IMAGE_SIZE, load_samples, view_count
from scripts.train import ROOT

DEFAULT_MANIFEST = ROOT / "data/train.csv"
DEFAULT_RUN = ROOT / "outputs/tuning"
VALIDATION_SOURCES = 50
SPLIT_SEED = 5190
PANORAMA_YAW_COUNT = 8
PANORAMA_PITCHES = (-15, 0, 15)
PANORAMA_FOV = 53
PANORAMA_VIEW_SIZE = (240, 320)
OPPOSITE_HEMISPHERE_MIN_YAW_DEG = 90
VALIDATION_TRAINING_IMAGE_FRACTION = 0.5
VALIDATION_TRAINING_SAMPLE_SEED = 5190


def split_samples(samples, validation_sources=0, seed=SPLIT_SEED):
    """Randomly hold out complete photo or panorama source rows."""
    if validation_sources < 0:
        raise ValueError("validation_sources must be nonnegative")
    if validation_sources >= len(samples) and validation_sources != 0:
        raise ValueError(
            f"Need more than {validation_sources} sources to leave training data; "
            f"found {len(samples)}"
        )
    chosen = set(random.Random(seed).sample(range(len(samples)), validation_sources))
    validation_paths = {samples[index].image_path for index in chosen}
    training = [sample for sample in samples if sample.image_path not in validation_paths]
    validation = [sample for sample in samples if sample.image_path in validation_paths]
    if not training or len(validation) != validation_sources:
        raise ValueError("Could not create the requested train/validation split")
    return training, validation


def split_record(samples, validation_metadata):
    """Recreate a recorded source split and reject a changed manifest or seed."""
    if not isinstance(validation_metadata, dict):
        raise ValueError("Training metadata does not contain a validation split")
    training, validation = split_samples(
        samples,
        validation_sources=int(validation_metadata["count"]),
        seed=int(validation_metadata["seed"]),
    )
    paths = [sample.image_path.as_posix() for sample in validation]
    if paths != validation_metadata.get("paths"):
        raise ValueError(
            "The validation source list no longer matches training.json; "
            "prepare and train again"
        )
    return training, validation


def training_plan(samples, validation_metadata):
    """Build training views and optionally sample half the 224px training images."""
    _, validation = split_record(samples, validation_metadata)
    items = validation_metadata.get("items")
    if not isinstance(items, list) or len(items) != len(validation):
        raise ValueError("Selected validation views are missing from training.json")
    item_by_path = {item["source_path"]: item for item in items}
    training = []
    counts_by_path = {}
    view_paths = {}
    for sample in samples:
        source_path = sample.image_path.as_posix()
        item = item_by_path.get(source_path)
        if item is None:
            training.append(sample)
            counts_by_path[sample.image_path] = view_count(sample)
        elif sample.image_type == "panorama":
            candidates = item.get("candidate_views", [])
            selected_index = item.get("view_index")
            if len(candidates) != 24 or not isinstance(selected_index, int):
                raise ValueError(f"Invalid panorama validation views for {source_path}")
            if not 0 <= selected_index < len(candidates):
                raise ValueError(f"Invalid selected panorama view for {source_path}")
            selected_yaw = float(item["yaw_deg"])
            remaining = []
            for index, candidate in enumerate(candidates):
                if index == selected_index:
                    continue
                yaw_delta = abs(float(candidate["yaw_deg"]) - selected_yaw) % 360
                yaw_distance = min(yaw_delta, 360 - yaw_delta)
                if yaw_distance >= OPPOSITE_HEMISPHERE_MIN_YAW_DEG:
                    remaining.append(Path(candidate["image_path"]))
            if not remaining:
                raise ValueError(f"No opposite-hemisphere views found for {source_path}")
            selected_path = Path(item["image_path"]).resolve().as_posix()
            if (
                selected_path
                != Path(candidates[selected_index]["image_path"]).resolve().as_posix()
            ):
                raise ValueError(f"Selected panorama view does not match its candidates: {source_path}")
            training.append(sample)
            counts_by_path[sample.image_path] = len(remaining)
            view_paths[sample.image_path] = remaining
    counts = [counts_by_path[sample.image_path] for sample in training]
    view_indices = {}
    if validation:
        sampling = validation_metadata.get("training_sampling") or {
            "fraction": VALIDATION_TRAINING_IMAGE_FRACTION,
            "seed": VALIDATION_TRAINING_SAMPLE_SEED,
        }
        fraction = float(sampling["fraction"])
        sampling_seed = int(sampling["seed"])
        if fraction != VALIDATION_TRAINING_IMAGE_FRACTION:
            raise ValueError("Validation training image fraction must remain 0.5")
        total_views = sum(counts)
        selected_global = set(
            random.Random(sampling_seed).sample(
                range(total_views), int(total_views * fraction)
            )
        )
        sampled_training = []
        sampled_counts = []
        sampled_view_paths = {}
        offset = 0
        for sample, count in zip(training, counts):
            local_indices = [
                index for index in range(count) if offset + index in selected_global
            ]
            offset += count
            if not local_indices:
                continue
            sampled_training.append(sample)
            sampled_counts.append(len(local_indices))
            if sample.image_path in view_paths:
                sampled_view_paths[sample.image_path] = [
                    view_paths[sample.image_path][index] for index in local_indices
                ]
            else:
                view_indices[sample.image_path] = local_indices
        training, counts, view_paths = (
            sampled_training, sampled_counts, sampled_view_paths
        )
    return training, validation, counts, view_paths, view_indices


def prepare_validation_views(samples, run_dir, seed=SPLIT_SEED):
    """Use panorama_split.py to create 24 candidates and pick one per panorama."""
    from tools import panorama_split

    items = []
    for sample in samples:
        source_path = sample.image_path.as_posix()
        if sample.image_type == "photo":
            items.append(
                dict(
                    source_path=source_path,
                    image_type="photo",
                    image_path=source_path,
                    view_index=None,
                    yaw_deg=None,
                    pitch_deg=None,
                )
            )
            continue

        source_key = hashlib.sha256(source_path.encode()).hexdigest()[:16]
        output_root = run_dir / "validation_views" / source_key
        args = panorama_split.parse_args(
            [
                "--input",
                str(sample.image_path),
                "--output",
                str(output_root),
                "--views",
                str(PANORAMA_YAW_COUNT),
                "--pitches",
                *(str(pitch) for pitch in PANORAMA_PITCHES),
                "--fov",
                str(PANORAMA_FOV),
                "--size",
                *(str(size) for size in PANORAMA_VIEW_SIZE),
            ]
        )
        panorama_split.run_batch(args)
        source_output = output_root / sample.image_path.stem
        manifest_path = source_output / "manifest.csv"
        with manifest_path.open(encoding="utf-8", newline="") as stream:
            views = list(csv.DictReader(stream))
        expected = PANORAMA_YAW_COUNT * len(PANORAMA_PITCHES)
        if len(views) != expected:
            raise ValueError(
                f"Expected {expected} panorama validation views, found {len(views)}"
            )

        item_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{source_path}".encode()).digest()[:8], "big"
        )
        view_index = random.Random(item_seed).randrange(len(views))
        selected = views[view_index]
        candidate_views = [
            dict(
                image_path=(source_output / view["view_image"]).resolve().as_posix(),
                yaw_deg=float(view["yaw_deg"]),
                pitch_deg=float(view["pitch_deg"]),
            )
            for view in views
        ]
        items.append(
            dict(
                source_path=source_path,
                image_type="panorama",
                image_path=candidate_views[view_index]["image_path"],
                view_index=view_index,
                yaw_deg=float(selected["yaw_deg"]),
                pitch_deg=float(selected["pitch_deg"]),
                candidate_views=candidate_views,
            )
        )
    return items


def validation_batches(samples, items, batch_size):
    """Load one 224px query and GPS target for each held-out source."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(samples) != len(items):
        raise ValueError("Validation source and selected-view counts differ")
    images, coordinates = [], []
    for sample, item in zip(samples, items):
        if item["source_path"] != sample.image_path.as_posix():
            raise ValueError("Validation view metadata is in a different source order")
        if item["image_type"] != sample.image_type:
            raise ValueError("Validation view metadata has the wrong source type")
        image_path = Path(item["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Validation view is missing: {image_path}; rerun --prepare"
            )
        with Image.open(image_path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            resized = rgb.resize(IMAGE_SIZE, Image.Resampling.BICUBIC)
            images.append(np.asarray(resized, dtype=np.uint8))
        coordinates.append((sample.latitude, sample.longitude))
        if len(images) == batch_size:
            chw = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))
            yield torch.from_numpy(chw), torch.tensor(coordinates, dtype=torch.float64)
            images, coordinates = [], []
    if images:
        chw = np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))
        yield torch.from_numpy(chw), torch.tensor(coordinates, dtype=torch.float64)


def haversine_m(prediction, target):
    lat1, lon1 = map(math.radians, prediction)
    lat2, lon2 = map(math.radians, target)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    h = min(1.0, max(0.0, h))
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


@torch.inference_mode()
def evaluate(manifest, run_dir, checkpoint, device, batch_size):
    record_path = run_dir / "training.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {record_path}")
    training_record = json.loads(record_path.read_text(encoding="utf-8"))
    split = training_record.get("validation")
    if not split or split.get("count", 0) == 0:
        raise ValueError("This checkpoint was trained without a validation split")

    all_samples = load_samples(manifest)
    training, validation, training_counts, _, _ = training_plan(all_samples, split)
    from scripts.finetune import fingerprint

    if fingerprint(training) != training_record.get("training_signature"):
        raise ValueError("Training sources changed since this checkpoint was created")
    if fingerprint(validation) != training_record.get("validation_signature"):
        raise ValueError("Validation sources changed since this checkpoint was created")
    items = split.get("items")
    if not isinstance(items, list) or len(items) != len(validation):
        raise ValueError("Selected validation views are missing from training.json")

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected_views = sum(training_counts)
    if len(state["reference_features"]) != expected_views:
        raise ValueError(
            "Checkpoint reference bank does not match the training split; "
            "run finetune again"
        )
    model = Model(weights_path=checkpoint)
    model.load_state_dict(state)
    model.to(device).eval()

    predictions, targets = [], []
    for pixels, labels in validation_batches(validation, items, batch_size):
        predictions.extend(model(pixels.to(device)).cpu().tolist())
        targets.extend(labels.tolist())
    distances = [haversine_m(pred, target) for pred, target in zip(predictions, targets)]
    ordered = sorted(distances)
    p90 = ordered[math.ceil(0.9 * len(ordered)) - 1]
    metrics = {
        "validation_sources": len(validation),
        "validation_seed": split["seed"],
        "mean_distance_m": sum(distances) / len(distances),
        "median_distance_m": median(distances),
        "p90_distance_m": p90,
        "within_10m_pct": 100 * sum(d <= 10 for d in distances) / len(distances),
        "within_25m_pct": 100 * sum(d <= 25 for d in distances) / len(distances),
        "within_50m_pct": 100 * sum(d <= 50 for d in distances) / len(distances),
    }
    output = run_dir / "validation_results.json"
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for key, value in metrics.items():
        if key not in {"validation_sources", "validation_seed"}:
            suffix = "%" if key.endswith("_pct") else " m"
            print(f"{key}: {value:.2f}{suffix}")
    print(f"Validation results: {output}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    checkpoint = args.checkpoint or args.run_dir / "model.pth"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    evaluate(args.manifest, args.run_dir, checkpoint, args.device, args.batch_size)


if __name__ == "__main__":
    main()
