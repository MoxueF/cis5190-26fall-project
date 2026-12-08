"""Fine-tune the final DINOv2 block, normalization and SALAD on 224px views."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

if __package__:
    from .model import Model, load_encoder
    from .preprocess import load_samples, training_batches
    from .train import ROOT, fit_head
    from .validation import (
        SPLIT_SEED, VALIDATION_TRAINING_IMAGE_FRACTION,
        VALIDATION_TRAINING_SAMPLE_SEED, prepare_validation_views, split_samples,
        training_plan,
    )
else:
    from model import Model, load_encoder
    from preprocess import load_samples, training_batches
    from train import ROOT, fit_head
    from validation import (
        SPLIT_SEED, VALIDATION_TRAINING_IMAGE_FRACTION,
        VALIDATION_TRAINING_SAMPLE_SEED, prepare_validation_views, split_samples,
        training_plan,
    )

MANIFEST = ROOT / "data/train.csv"
OUT = ROOT / "outputs/final"


def reference_samples(manifest):
    """Load all validated source images listed in the supplied manifest."""
    samples = load_samples(manifest)
    if not samples:
        raise ValueError(f"No training samples found in {manifest}")
    return samples


def fingerprint(samples):
    """Fingerprint ordered manifest records and their source files."""
    digest = hashlib.sha256()
    for sample in samples:
        stat = sample.image_path.stat()
        record = (
            sample.contributor,
            sample.image_path.as_posix(),
            sample.image_type,
            sample.latitude,
            sample.longitude,
            stat.st_size,
            stat.st_mtime_ns,
        )
        serialized = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        digest.update(serialized.encode())
        digest.update(b"\n")
    return digest.hexdigest()


@torch.no_grad()
def prepare(out, device, manifest, validation_sources=0, seed=SPLIT_SEED):
    samples = reference_samples(manifest)
    _, validation = split_samples(samples, validation_sources, seed)
    validation_paths = [sample.image_path.as_posix() for sample in validation]
    validation_items = prepare_validation_views(validation, out, seed) if validation else []
    validation_record = dict(
        count=len(validation), seed=seed, paths=validation_paths, items=validation_items,
        training_sampling={
            "fraction": VALIDATION_TRAINING_IMAGE_FRACTION,
            "seed": VALIDATION_TRAINING_SAMPLE_SEED,
        } if validation else None,
    )
    training, validation, counts, view_paths, view_indices = training_plan(
        samples, validation_record
    )
    signature = fingerprint(training)
    validation_signature = fingerprint(validation)
    net = Model(encoder=load_encoder()).to(device)
    tokens = torch.empty(sum(counts), 257, 768)
    offset = 0

    def capture(module, args):
        tokens[offset:offset + len(args[0])].copy_(args[0])

    hook = net.encoder.backbone["model"].blocks[-1].register_forward_pre_hook(capture)
    features, gps = [], []
    try:
        for pixels, labels in training_batches(training, 8, view_paths, view_indices):
            features.append(net.encode(pixels).cpu())
            gps.append(labels)
            offset += len(labels)
            if offset % 400 == 0 or offset == len(tokens):
                print("Training views", offset, "/", len(tokens), flush=True)
    finally:
        hook.remove()
    if (
        offset != len(tokens)
        or fingerprint(training) != signature
        or fingerprint(validation) != validation_signature
    ):
        raise RuntimeError("Training data changed during extraction")
    out.mkdir(parents=True, exist_ok=True)
    cache = dict(
        tokens=tokens,
        features=torch.cat(features),
        gps=torch.cat(gps),
        counts=counts,
        signature=signature,
        validation_signature=validation_signature,
        source_count=len(training),
        validation_count=len(validation),
        validation_seed=seed,
        validation_paths=validation_paths,
        validation_items=validation_items,
        training_counts=counts,
        training_view_paths={
            path.as_posix(): [view.as_posix() for view in paths]
            for path, paths in view_paths.items()
        },
        training_view_indices={
            path.as_posix(): indices for path, indices in view_indices.items()
        },
        training_sampling=validation_record["training_sampling"],
    )
    torch.save(cache, out / "train_cache.pt")


def mine(features, gps, counts):
    """Match nearby views of different originals and mine distant look-alikes."""
    source = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    scale = torch.stack((gps.new_tensor(1), gps[:, 0].mean().deg2rad().cos()))
    xy = (gps - gps.mean(0)).deg2rad() * 6_371_000 * scale
    triplets = []
    for anchors in torch.arange(len(features)).split(512):
        distances = torch.cdist(xy[anchors], xy)
        near = (distances <= 15) & (source[anchors, None] != source)
        far = distances >= 40
        similarity = features[anchors] @ features.T
        score, pos = similarity.masked_fill(~near, -torch.inf).max(1)
        neg = similarity.masked_fill(~far, -torch.inf).argmax(1)
        valid = (score >= 0.20) & far.any(1)
        triplets.append(torch.stack((anchors, pos, neg), dim=1)[valid])
    return torch.cat(triplets)


def metric_loss(a, p, n):
    """Double-margin contrastive loss for normalized descriptors."""
    pull = (0.55 - (a * p).sum(1)).relu()
    push = ((a * n).sum(1) - 0.25).relu()
    return pull + push


def finetune(
    out, device, epochs, batch_size, manifest,
    validation_sources=0, seed=SPLIT_SEED,
):
    torch.manual_seed(seed)
    data = torch.load(out / "train_cache.pt", weights_only=True, mmap=True)
    samples = reference_samples(manifest)
    _, validation = split_samples(samples, validation_sources, seed)
    validation_paths = [sample.image_path.as_posix() for sample in validation]
    validation_record = dict(count=len(validation), seed=seed,
                             paths=validation_paths,
                             items=data.get("validation_items", []),
                             training_sampling=data.get("training_sampling"))
    training, validation, counts, view_paths, view_indices = training_plan(
        samples, validation_record
    )
    validation_signature = fingerprint(validation)
    if (
        data["signature"] != fingerprint(training)
        or data.get("validation_signature") != validation_signature
        or data.get("training_counts") != counts
        or data.get("source_count") != len(training)
        or data.get("validation_count") != len(validation)
        or data.get("validation_seed") != seed
        or data.get("validation_paths") != validation_paths
        or len(data.get("validation_items", [])) != len(validation)
    ):
        raise ValueError("Training data changed. Run --prepare again.")
    tokens, frozen, gps = data["tokens"], data["features"], data["gps"]
    if {
        path.as_posix(): [view.as_posix() for view in paths]
        for path, paths in view_paths.items()
    } != data.get("training_view_paths", {}):
        raise ValueError("Training panorama views changed. Run --prepare again.")
    if {
        path.as_posix(): indices for path, indices in view_indices.items()
    } != data.get("training_view_indices", {}):
        raise ValueError("Training image sample changed. Run --prepare again.")
    net = Model(encoder=load_encoder()).to(device)
    dino = net.encoder.backbone["model"]
    # Keep SALAD dropout off so each triplet uses the same metric as inference.
    tail = torch.nn.Sequential(dino.blocks[-1], dino.norm, net.encoder.aggregator)
    tail.requires_grad_(True).eval()
    optimizer = torch.optim.AdamW([
        {"params": tail[:2].parameters(), "lr": 2e-4},
        {"params": tail[2].parameters(), "lr": 2e-6},
    ], weight_decay=0.01)

    @torch.no_grad()
    def describe():
        return torch.cat([tail(x.to(device)).cpu() for x in tokens.split(8)])

    with torch.no_grad():
        torch.testing.assert_close(tail(tokens[:8].to(device)).cpu(), frozen[:8])
    features = frozen
    history = []
    for epoch in range(epochs):
        triples = mine(features, gps, counts)
        if not len(triples):
            raise ValueError("No valid training triplets")
        order = torch.randperm(len(triples))
        total_loss = active = 0
        print("Epoch", epoch + 1, "triplets", len(triples), flush=True)
        for step, batch in enumerate(triples[order].split(batch_size), start=1):
            ids = batch.T.reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            z = tail(tokens[ids].to(device))
            a, p, n = z.chunk(3)
            hinge = metric_loss(a, p, n)
            drift = (z - frozen[ids].to(device)).square().sum(1).mean()
            loss = hinge.mean() + 0.10 * drift
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(batch)
            active += (hinge > 0).sum().item()
            if step % 50 == 0:
                seen = min(step * batch_size, len(triples))
                print("Step", step, "loss", total_loss / seen, flush=True)
        features = describe()
        stats = dict(epoch=epoch + 1, triplets=len(triples), active=active,
                     loss=total_loss / len(triples),
                     mean_cosine_to_frozen=(features * frozen).sum(1).mean().item())
        history.append(stats)
        print(stats, flush=True)

    state = net.cpu().state_dict()
    state.update(fit_head(features, gps, counts))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / "model.pth")
    (out / "training.json").write_text(json.dumps(dict(
        objective="contrastive", seed=seed, batch_size=batch_size,
        training_signature=data["signature"], train_sources=len(training),
        validation_signature=data["validation_signature"],
        train_views=len(features),
        validation=dict(
            count=len(validation), seed=seed, paths=validation_paths,
            items=data["validation_items"],
            training_sampling=data.get("training_sampling"),
        ),
        yaw_count=16, history=history), indent=2), encoding="utf-8")
    print("Saved", out / "model.pth", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--validation-sources",
        dest="validation_sources",
        type=int,
        default=0,
        help=(
            "Select this many sources for validation; selected panoramas also "
            "contribute opposite-hemisphere views to training."
        ),
    )
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.validation_sources < 0:
        parser.error("Epochs and batch size must be positive; validation count nonnegative")
    torch.set_num_threads(6)
    if args.prepare:
        prepare(args.out, args.device, args.manifest, args.validation_sources, args.seed)
    else:
        finetune(
            args.out, args.device, args.epochs, args.batch_size, args.manifest,
            args.validation_sources, args.seed,
        )
