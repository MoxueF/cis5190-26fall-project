"""Metric learning experiments from the repository root.

    python scripts/finetune.py --prepare
    python scripts/finetune.py
    python scripts/evaluate_triplet.py
    python scripts/finetune.py --loss contrastive
    python scripts/evaluate_contrastive.py

Use --yaw-count 17 on all five commands to reproduce the historical 51 views.
Preparation caches the inputs to the last DINOv2 block (about 3.5 GiB).
The cache can be discarded once the final model is saved. Rebuild it after
changes to the training data, preprocessing, or frozen encoder.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

if __package__:
    from .model import Model, load_encoder
    from .preprocess import PITCH_ANGLES, load_samples, training_batches, view_count
    from .train import DEFAULT_YAW_COUNT, ROOT, fit_head
else:
    from model import Model, load_encoder
    from preprocess import PITCH_ANGLES, load_samples, training_batches, view_count
    from train import DEFAULT_YAW_COUNT, ROOT, fit_head

MANIFEST = ROOT / "data/train.csv"


def fingerprint(samples):
    digest = hashlib.sha256(MANIFEST.read_bytes())
    for sample in samples:
        stat = sample.image_path.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


@torch.no_grad()
def prepare(out, device, yaw_count=DEFAULT_YAW_COUNT):
    samples = load_samples(MANIFEST)
    signature = fingerprint(samples)
    counts = [view_count(s, yaw_count) for s in samples]
    net = Model(encoder=load_encoder()).to(device)
    tokens = torch.empty(sum(counts), 257, 768)
    offset = 0

    def capture(module, args):
        tokens[offset:offset + len(args[0])].copy_(args[0])

    hook = net.encoder.backbone["model"].blocks[-1].register_forward_pre_hook(capture)
    features, gps = [], []
    try:
        for pixels, labels in training_batches(samples, 8, yaw_count):
            features.append(net.encode(pixels).cpu())
            gps.append(labels)
            offset += len(labels)
            if offset % 400 == 0 or offset == len(tokens):
                print("Training views", offset, "/", len(tokens), flush=True)
    finally:
        hook.remove()
    if offset != len(tokens) or fingerprint(samples) != signature:
        raise RuntimeError("Training data changed during extraction")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(tokens=tokens, features=torch.cat(features), gps=torch.cat(gps),
                    counts=counts, signature=signature), out / "train_cache.pt")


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


def metric_loss(a, p, n, objective):
    if objective == "triplet":
        return (0.10 + (a * (n - p)).sum(1)).relu()
    if objective == "contrastive":
        # Double-margin cosine contrastive loss for unit-length embeddings.
        # A satisfactory positive cannot compensate for a confusing negative.
        pull = (0.55 - (a * p).sum(1)).relu()
        push = ((a * n).sum(1) - 0.25).relu()
        return pull + push
    raise ValueError(f"Unknown objective: {objective}")


def finetune(
    out, device, epochs, batch_size, objective="triplet", cache_dir=None,
    yaw_count=DEFAULT_YAW_COUNT,
):
    torch.manual_seed(5190)
    data = torch.load((cache_dir or out) / "train_cache.pt", weights_only=True, mmap=True)
    samples = load_samples(MANIFEST)
    counts = [view_count(s, yaw_count) for s in samples]
    if data["signature"] != fingerprint(samples) or data["counts"] != counts:
        raise ValueError("Training data changed. Run --prepare again.")
    tokens, frozen, gps = data["tokens"], data["features"], data["gps"]
    net = Model(encoder=load_encoder()).to(device)
    dino = net.encoder.backbone["model"]
    # Keep SALAD dropout off so each triplet uses the same metric as inference.
    tail = torch.nn.Sequential(dino.blocks[-1], dino.norm, net.encoder.aggregator)
    tail.requires_grad_(True).eval()
    optimizer = torch.optim.AdamW([
        {"params": tail[:2].parameters(), "lr": 2e-6},
        {"params": tail[2].parameters(), "lr": 2e-5},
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
            hinge = metric_loss(a, p, n, objective)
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
        objective=objective, seed=5190, batch_size=batch_size, training_signature=data["signature"],
        yaw_count=yaw_count, views=len(features), history=history), indent=2))
    print("Saved", out / "model.pth", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=("triplet", "contrastive"), default="triplet")
    parser.add_argument("--yaw-count", type=int, default=DEFAULT_YAW_COUNT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.yaw_count) < 1:
        parser.error("Epochs, batch size and yaw count must be positive")
    torch.set_num_threads(6)
    views = args.yaw_count * len(PITCH_ANGLES)
    out = args.out or ROOT / "outputs" / f"{args.loss}_{views}"
    cache_dir = args.cache_dir or args.out or ROOT / "outputs" / f"triplet_{views}"
    if args.prepare:
        prepare(cache_dir, args.device, args.yaw_count)
    else:
        finetune(
            out, args.device, args.epochs, args.batch_size, args.loss, cache_dir,
            args.yaw_count,
        )
