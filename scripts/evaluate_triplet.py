"""Paired comparison on the external phone photos used in compare_reshoot.py."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .model import Model
    from .preprocess import PITCH_ANGLES, Sample, _views
    from .train import DEFAULT_YAW_COUNT
else:
    from model import Model
    from preprocess import PITCH_ANGLES, Sample, _views
    from train import DEFAULT_YAW_COUNT

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"2026-12_asasun287": 1140, "2025-12_tianyi": 1907}


def prepare(path):
    return next(_views(Sample("test", path, "photo", 0.0, 0.0)))


def read_set(folder, count):
    with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [folder / row["image_path"] for row in rows]
    if len(rows) != count or len(set(paths)) != count:
        raise ValueError(f"Expected {count} unique test paths in {folder}")
    gps = np.array([[float(r["latitude"]), float(r["longitude"])] for r in rows])
    pixels = torch.empty((count, 3, 224, 224), dtype=torch.uint8)
    with ThreadPoolExecutor(5) as pool:
        for i in range(0, count, 32):
            images = list(pool.map(prepare, paths[i : i + 32]))
            pixels[i : i + 32] = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    return rows, gps, pixels


@torch.inference_mode()
def predict(path, datasets, device):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    model = Model(weights_path=path)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().to(device)
    features = {}
    for name, (_, _, pixels) in datasets.items():
        features[name] = torch.cat([model.encode(x).cpu() for x in pixels.split(8)])
        print(f"Encoded {name} with {path}", flush=True)
    # Match the original comparison's CPU KRR prediction in batches of 64.
    model.cpu()
    return {
        name: torch.cat([model.predict_descriptors(x) for x in z.split(64)]).numpy()
        for name, z in features.items()
    }


def haversine_m(pred, gps):
    if pred.shape != gps.shape or not np.isfinite([pred, gps]).all():
        raise ValueError("Expected one finite predicted and target GPS pair per row")
    dlat, dlon = np.radians(gps - pred).T
    cosines = np.cos(np.radians(gps[:, 0])) * np.cos(np.radians(pred[:, 0]))
    h = np.sin(dlat / 2) ** 2 + cosines * np.sin(dlon / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(h.clip(0, 1)))


def stats(d):
    return {
        "n": len(d),
        "mean_m": float(d.mean()),
        "median_m": float(np.median(d)),
        "p90_m": float(np.percentile(d, 90)),
        **{f"within_{t}m": int((d <= t).sum()) for t in (5, 10, 20, 50)},
        "over_100m": int((d > 100).sum()),
    }


def compare(frozen, triplet):
    delta = triplet - frozen
    return {
        "frozen": stats(frozen),
        "triplet": stats(triplet),
        "mean_delta_m": float(delta.mean()),
        "improved": int((delta < 0).sum()),
        "worsened": int((delta > 0).sum()),
        "unchanged": int((delta == 0).sum()),
    }


def evaluation_paths(parser, objective):
    parser.add_argument("--yaw-count", type=int, default=DEFAULT_YAW_COUNT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    if objective == "contrastive":
        parser.add_argument("--prior", type=Path)
    args = parser.parse_args()
    if args.yaw_count < 1:
        parser.error("Yaw count must be positive")
    views = args.yaw_count * len(PITCH_ANGLES)
    outputs = ROOT / "outputs"
    args.baseline = args.baseline or outputs / f"joint_20261205_{views}" / "model.pth"
    args.output = args.output or outputs / f"{objective}_{views}"
    if objective == "contrastive":
        args.prior = args.prior or outputs / f"triplet_{views}"
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, default=ROOT.parent / "output/external_tests")
    args = evaluation_paths(parser, "triplet")
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    paths = {"frozen": args.baseline, "triplet": args.output / "model.pth"}
    report = {"sha256": {}, "device": args.device}
    for key, path in paths.items():
        with path.open("rb") as f:
            report["sha256"][key] = hashlib.file_digest(f, "sha256").hexdigest()
    datasets = {}
    for name, count in DATASETS.items():
        datasets[name] = read_set(args.test_root / name, count)
        print(f"Prepared {name} ({count})", flush=True)
    frozen, triplet = [predict(p, datasets, args.device) for p in paths.values()]
    errors = []
    for name, (rows, gps, _) in datasets.items():
        a, b = frozen[name], triplet[name]
        x, y = haversine_m(a, gps), haversine_m(b, gps)
        errors.append(np.stack([x, y]))
        report[name] = compare(x, y)
        with (args.output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "image_path", "latitude", "longitude",
                "frozen_latitude", "frozen_longitude", "frozen_error_m",
                "triplet_latitude", "triplet_longitude", "triplet_error_m", "delta_m",
            ])
            for i, row in enumerate(rows):
                w.writerow([row["image_path"], *gps[i], *a[i], x[i], *b[i], y[i], y[i] - x[i]])
    report["combined"] = compare(*np.concatenate(errors, axis=1))
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
