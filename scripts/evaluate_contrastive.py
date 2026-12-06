"""Evaluate the contrastive checkpoint against the two saved paired predictions."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import evaluate_triplet as ev
else:
    import evaluate_triplet as ev

MODELS = ("frozen", "triplet", "contrastive")
PAIRS = tuple(combinations(MODELS, 2))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prior_predictions(path, rows, gps, original):
    with path.open(encoding="utf-8-sig", newline="") as f:
        saved = list(csv.DictReader(f))
    if [r["image_path"] for r in saved] != [r["image_path"] for r in rows]:
        raise ValueError(f"Image order or paths changed in {path}")

    def coordinates(prefix):
        return np.array([
            [float(r[prefix + "latitude"]), float(r[prefix + "longitude"])]
            for r in saved
        ])

    if not np.array_equal(coordinates(""), gps):
        raise ValueError(f"GPS targets changed in {path}")
    predictions = {}
    for key in ("frozen", "triplet"):
        predictions[key] = coordinates(key + "_")
        d = ev.haversine_m(predictions[key], gps)
        recorded = [float(r[key + "_error_m"]) for r in saved]
        if not np.allclose(d, recorded, atol=1e-8, rtol=0):
            raise ValueError(f"Inconsistent {key} distances in {path}")
        if not all(
            np.isclose(v, original[key][k], atol=1e-8, rtol=0)
            for k, v in ev.stats(d).items()
        ):
            raise ValueError(f"Saved {key} metrics do not match {path}")
    return predictions


def summarize(errors):
    result = {key: ev.stats(d) for key, d in errors.items()}
    for old, new in PAIRS:
        delta = errors[new] - errors[old]
        result[f"{new}_vs_{old}"] = {
            "mean_delta_m": float(delta.mean()),
            "improved": int((delta < 0).sum()),
            "worsened": int((delta > 0).sum()),
            "unchanged": int((delta == 0).sum()),
        }
    return result


def write_predictions(path, rows, gps, preds, errors):
    header = ["image_path", "latitude", "longitude"]
    for key in MODELS:
        header.extend([f"{key}_latitude", f"{key}_longitude", f"{key}_error_m"])
    header.extend(f"{new}_minus_{old}_m" for old, new in PAIRS)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, row in enumerate(rows):
            values = [row["image_path"], *gps[i]]
            for key in MODELS:
                values.extend([*preds[key][i], errors[key][i]])
            values.extend(errors[b][i] - errors[a][i] for a, b in PAIRS)
            writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-root", type=Path, default=ev.ROOT.parent / "output/external_tests"
    )
    args = ev.evaluation_paths(parser, "contrastive")
    if args.output.resolve() == args.prior.resolve():
        parser.error("Output and prior results must be separate directories")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    previous = json.loads((args.prior / "metrics.json").read_text(encoding="utf-8"))
    hashes = {"frozen": digest(args.baseline), "triplet": digest(args.prior / "model.pth")}
    if hashes != previous["sha256"]:
        raise ValueError("Historical checkpoint hashes differ from the paired evaluation")
    checkpoint = args.output / "model.pth"
    hashes["contrastive"] = digest(checkpoint)
    report = {"sha256": hashes, "device": args.device, "prior_device": previous["device"]}
    datasets, predictions = {}, {}
    for name, count in ev.DATASETS.items():
        datasets[name] = ev.read_set(args.test_root / name, count)
        rows, gps, _ = datasets[name]
        predictions[name] = prior_predictions(
            args.prior / f"{name}.csv", rows, gps, previous[name]
        )
        print(f"Verified {name} ({count})", flush=True)
    contrastive = ev.predict(checkpoint, datasets, args.device)
    combined = {key: [] for key in MODELS}
    for name, (rows, gps, _) in datasets.items():
        preds = predictions[name]
        preds["contrastive"] = contrastive[name]
        errors = {key: ev.haversine_m(preds[key], gps) for key in MODELS}
        for key in MODELS:
            combined[key].append(errors[key])
        report[name] = summarize(errors)
        write_predictions(args.output / f"{name}.csv", rows, gps, preds, errors)
    report["combined"] = summarize({k: np.concatenate(v) for k, v in combined.items()})
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
