"""Create a fixed 50-photo holdout and score its GPS predictions."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch

from scripts.model import Model
from scripts.preprocess import load_samples, training_batches, view_count
from scripts.train import ROOT

DEFAULT_MANIFEST = ROOT / "data/train.csv"
DEFAULT_RUN = ROOT / "outputs/tuning"
VALIDATION_PHOTOS = 50
SPLIT_SEED = 5190


def split_samples(samples, validation_photos=VALIDATION_PHOTOS, seed=SPLIT_SEED):
    """Hold out a seeded random photo subset; keep every panorama in training."""
    import random

    if validation_photos < 0:
        raise ValueError("validation_photos must be nonnegative")
    photos = [sample for sample in samples if sample.image_type == "photo"]
    if validation_photos >= len(photos) and validation_photos != 0:
        raise ValueError(
            f"Need more than {validation_photos} photos to leave photos for training; "
            f"found {len(photos)}"
        )
    chosen = set(random.Random(seed).sample(range(len(photos)), validation_photos))
    validation_paths = {photos[index].image_path for index in chosen}
    training = [sample for sample in samples if sample.image_path not in validation_paths]
    validation = [sample for sample in samples if sample.image_path in validation_paths]
    if not training or len(validation) != validation_photos:
        raise ValueError("Could not create the requested train/validation split")
    return training, validation


def split_record(samples, validation_metadata):
    """Recreate a recorded split and reject a changed manifest or seed."""
    if not isinstance(validation_metadata, dict):
        raise ValueError("Training metadata does not contain a validation split")
    training, validation = split_samples(
        samples,
        validation_photos=int(validation_metadata["count"]),
        seed=int(validation_metadata["seed"]),
    )
    paths = [sample.image_path.as_posix() for sample in validation]
    if paths != validation_metadata.get("paths"):
        raise ValueError(
            "The validation photo list no longer matches training.json; "
            "prepare and train again"
        )
    return training, validation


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
    training, validation = split_record(all_samples, split)
    from scripts.finetune import fingerprint

    if fingerprint(training) != training_record.get("training_signature"):
        raise ValueError("Training sources changed since this checkpoint was created")
    if len(validation) != int(split["count"]):
        raise ValueError(
            f"Expected {split['count']} validation photos, found {len(validation)}"
        )

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    expected_views = sum(view_count(sample) for sample in training)
    if len(state["reference_features"]) != expected_views:
        raise ValueError(
            "Checkpoint reference bank does not match the training split; "
            "run finetune again"
        )
    model = Model(weights_path=checkpoint)
    model.load_state_dict(state)
    model.to(device).eval()

    predictions, targets = [], []
    for pixels, labels in training_batches(validation, batch_size):
        predictions.extend(model(pixels.to(device)).cpu().tolist())
        targets.extend(labels.tolist())
    distances = [haversine_m(pred, target) for pred, target in zip(predictions, targets)]
    ordered = sorted(distances)
    p90 = ordered[math.ceil(0.9 * len(ordered)) - 1]
    metrics = {
        "validation_photos": len(validation),
        "validation_seed": split["seed"],
        "mean_distance_m": sum(distances) / len(distances),
        "median_distance_m": median(distances),
        "p90_distance_m": p90,
        "within_10m_pct": 100 * sum(d <= 10 for d in distances) / len(distances),
        "within_25m_pct": 100 * sum(d <= 25 for d in distances) / len(distances),
        "within_50m_pct": 100 * sum(d <= 50 for d in distances) / len(distances),
    }
    metrics["predictions"] = [
        {
            "image_path": sample.image_path.as_posix(),
            "actual": target,
            "predicted": prediction,
            "distance_m": distance,
        }
        for sample, target, prediction, distance in zip(
            validation, targets, predictions, distances
        )
    ]
    output = run_dir / "validation_results.json"
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for key, value in metrics.items():
        if key != "predictions":
            suffix = "%" if key.endswith("_pct") else " m" if key.endswith("_m") else ""
            print(f"{key}: {value:.2f}{suffix}" if isinstance(value, float) else f"{key}: {value}")
    print(f"Per-photo results: {output}")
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
