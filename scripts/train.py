import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

if __package__:
    from .model import FEATURE_DIM, WEIGHTS, Model, load_encoder
    from .preprocess import load_samples, training_batches, view_count
else:
    from model import FEATURE_DIM, WEIGHTS, Model, load_encoder
    from preprocess import load_samples, training_batches, view_count

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAW_COUNT = 16


def fit_head(
    features: torch.Tensor,
    gps: torch.Tensor,
    views_per_image: Sequence[int],
    kernel_width: float = 0.02,
    ridge: float = 1.0,
) -> dict[str, torch.Tensor]:
    counts = torch.tensor(views_per_image, device=features.device, dtype=torch.long)
    if (
        features.ndim != 2
        or gps.shape != (len(features), 2)
        or not len(counts)
        or counts.min() < 1
        or counts.sum() != len(features)
    ):
        raise ValueError("Each view must have a descriptor, GPS label and source image")
    if not (
        math.isfinite(kernel_width)
        and kernel_width > 0
        and math.isfinite(ridge)
        and ridge > 0
    ):
        raise ValueError("Kernel width and ridge must be finite and positive")
    if not torch.isfinite(gps).all() or not torch.allclose(
        features.norm(dim=1), torch.ones_like(features[:, 0]), atol=1e-5, rtol=0
    ):
        raise ValueError("Expected finite GPS labels and unit-length descriptors")

    gps = gps.to(device=features.device, dtype=torch.float64)
    origin = gps.mean(dim=0)
    scale = (
        math.radians(1)
        * 6_371_000
        * torch.stack((torch.ones_like(origin[0]), torch.deg2rad(origin[0]).cos()))
    )
    targets = torch.cat(((gps - origin) * scale, torch.ones_like(gps[:, :1])), dim=1)

    # Split each original's weight across its views and normalize to mean one.
    weights = counts.double().reciprocal().repeat_interleave(counts)
    weights /= weights.mean()
    kernel = (features @ features.T).double().sub_(1).div_(kernel_width).exp_()
    kernel.diagonal().fill_(1).add_(ridge / weights)
    coefficients = torch.cholesky_solve(targets, torch.linalg.cholesky(kernel))
    return {
        "reference_features": features,
        "coefficients": coefficients,
        "targets": targets,
        "origin_degrees": origin,
        "meters_per_degree": scale,
        "kernel_width": origin.new_tensor(kernel_width),
    }


@torch.inference_mode()
def train(
    manifest: Path,
    weights: Path,
    output: Path,
    device: str,
    batch_size: int,
    yaw_count: int = DEFAULT_YAW_COUNT,
):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    samples = load_samples(manifest)
    if output.resolve() in {
        manifest.resolve(),
        weights.resolve(),
        *(s.image_path for s in samples),
    }:
        raise ValueError("Model output must be separate from training inputs")
    counts = [view_count(sample, yaw_count) for sample in samples]
    total = sum(counts)
    features = torch.empty(total, FEATURE_DIM, dtype=torch.float32)
    gps = torch.empty(total, 2, dtype=torch.float64)
    model = Model(encoder=load_encoder(weights)).to(device)
    offset = 0
    print(
        f"Training on {len(samples)} originals ({total} views), using {device}.",
        flush=True,
    )
    for pixels, labels in training_batches(samples, batch_size, yaw_count):
        end = offset + len(pixels)
        features[offset:end].copy_(model.encode(pixels))
        gps[offset:end].copy_(labels)
        if end // 500 != offset // 500 or end == total:
            print(f"Encoded {end}/{total}", flush=True)
        offset = end
    if offset != total:
        raise ValueError(f"Expected {total} views, received {offset}")

    state = model.cpu().state_dict()
    state.update(fit_head(features, gps, counts))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pth", delete=False) as handle:
        staged = Path(handle.name)
    try:
        torch.save(state, staged)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Train the three-contributor Image2GPS model."
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/joint/model.pth")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--yaw-count",
        type=int,
        default=DEFAULT_YAW_COUNT,
        help="Horizontal directions per panorama (default 16).",
    )
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    torch.set_float32_matmul_precision("highest")
    train(
        args.manifest, args.weights, args.output, args.device, args.batch_size, args.yaw_count
    )


if __name__ == "__main__":
    main()
