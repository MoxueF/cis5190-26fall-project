"""Frozen and contrastively fine-tuned ResNet-50 with the project's GPS head."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

if __package__:
    from . import evaluate_triplet as ev
    from .finetune import MANIFEST, fingerprint, metric_loss, mine
    from .model import Model
    from .preprocess import _batch, _views, load_samples, view_count
    from .train import DEFAULT_YAW_COUNT, ROOT, fit_head
else:
    import evaluate_triplet as ev
    from finetune import MANIFEST, fingerprint, metric_loss, mine
    from model import Model
    from preprocess import _batch, _views, load_samples, view_count
    from train import DEFAULT_YAW_COUNT, ROOT, fit_head

OUT = ROOT / "outputs/resnet50_48"
WEIGHTS = ROOT / "checkpoints/resnet50-11ad3fa6.pth"
SHA = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"


class Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=1)


def build(pretrained=True):
    net = resnet50(weights=None)
    if pretrained:
        with WEIGHTS.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Expected torchvision ResNet50_Weights.IMAGENET1K_V2")
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = Normalize()
    return Model(encoder=net).eval()


def batches(samples):
    def decode(sample):
        return list(_views(sample, DEFAULT_YAW_COUNT))

    # Keep the manifest order while bounding decoded images in flight.
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(samples), 8):
            group = samples[i:i + 8]
            for s, views in zip(group, pool.map(decode, group), strict=True):
                for start in range(0, len(views), 32):
                    images = views[start:start + 32]
                    yield _batch(images, [(s.latitude, s.longitude)] * len(images))


@torch.no_grad()
def prepare(device):
    samples = load_samples(MANIFEST)
    signature = fingerprint(samples)
    counts = [view_count(s, DEFAULT_YAW_COUNT) for s in samples]
    net = build().to(device)
    tokens = torch.empty(sum(counts), 1024, 14, 14)
    offset = 0

    def capture(module, args):
        tokens[offset:offset + len(args[0])].copy_(args[0])

    hook = net.encoder.layer4.register_forward_pre_hook(capture)
    features, gps = [], []
    try:
        for pixels, labels in batches(samples):
            features.append(net.encode(pixels).cpu())
            gps.append(labels)
            offset += len(labels)
            if offset // 250 != (offset - len(labels)) // 250 or offset == len(tokens):
                print("ResNet-50 training views", offset, "/", len(tokens), flush=True)
    finally:
        hook.remove()
    if offset != len(tokens) or fingerprint(samples) != signature:
        raise RuntimeError("Training data changed during extraction")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(tokens=tokens, features=torch.cat(features), gps=torch.cat(gps),
                    counts=counts, signature=signature), OUT / "train_cache.pt")


def load_model(path, device="cpu"):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    model = build(pretrained=False)
    model.reference_features = torch.empty_like(state["reference_features"])
    model.coefficients = torch.empty_like(state["coefficients"])
    model.targets = torch.empty_like(state["targets"])
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to(device)


def train(device):
    torch.manual_seed(5190)
    cache = torch.load(OUT / "train_cache.pt", weights_only=True, mmap=True)
    samples = load_samples(MANIFEST)
    counts = [view_count(s, DEFAULT_YAW_COUNT) for s in samples]
    if cache["signature"] != fingerprint(samples) or cache["counts"] != counts:
        raise ValueError("Training inputs changed, rebuild the cache")
    tokens, frozen, gps = cache["tokens"], cache["features"], cache["gps"]
    model = build().to(device)
    net = model.encoder
    tail = nn.Sequential(net.layer4, net.avgpool, nn.Flatten(1), net.fc)
    tail.requires_grad_(True).eval()  # Preserve pretrained BN running statistics.
    with torch.no_grad():
        torch.testing.assert_close(tail(tokens[:32].to(device)).cpu(), frozen[:32])

    def save(name, features):
        state = {k: v.cpu() for k, v in model.state_dict().items()}
        state.update(fit_head(features, gps, counts))
        torch.save(state, OUT / f"{name}.pth")
        print("Saved", name, flush=True)

    save("frozen", frozen)
    features = frozen
    optimizer = torch.optim.AdamW(tail.parameters(), lr=2e-5, weight_decay=0.01)
    history = []
    for epoch in range(2):
        triples = mine(features, gps, counts)
        if not len(triples):
            raise ValueError("No valid training triplets")
        print("Epoch", epoch + 1, "training triplets", len(triples), flush=True)
        total = 0.
        for batch in triples[torch.randperm(len(triples))].split(16):
            ids = batch.T.reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            z = tail(tokens[ids].to(device))
            hinge = metric_loss(*z.chunk(3), "contrastive")
            drift = (z - frozen[ids].to(device)).square().sum(1).mean()
            loss = hinge.mean() + 0.10 * drift
            loss.backward()
            nn.utils.clip_grad_norm_(tail.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        with torch.no_grad():
            features = torch.cat([tail(x.to(device)).cpu() for x in tokens.split(32)])
        history.append(dict(epoch=epoch + 1, triplets=len(triples),
                            loss=total / len(triples),
                            cosine_to_frozen=(features * frozen).sum(1).mean().item()))
        print(history[-1], flush=True)
    save("contrastive", features)
    (OUT / "training.json").write_text(json.dumps(dict(
        seed=5190, weights_sha256=SHA, training_signature=cache["signature"],
        views=len(features), history=history, trainable=sum(p.numel() for p in tail.parameters()),
    ), indent=2))


@torch.inference_mode()
def evaluate(device, test_root):
    import numpy as np

    report = {"device": device, "sha256": {}}
    datasets = {name: ev.read_set(test_root / name, n) for name, n in ev.DATASETS.items()}
    predictions = {name: {} for name in datasets}
    for key in ("frozen", "contrastive"):
        path = OUT / f"{key}.pth"
        with path.open("rb") as f:
            report["sha256"][key] = hashlib.file_digest(f, "sha256").hexdigest()
        model = load_model(path, device)
        encoded = {}
        for name, (_, _, pixels) in datasets.items():
            encoded[name] = torch.cat([model.encode(x).cpu() for x in pixels.split(8)])
        model.cpu()
        for name, z in encoded.items():
            pred = torch.cat([model.predict_descriptors(x) for x in z.split(64)])
            predictions[name][key] = pred.numpy()
    errors = []
    for name, (rows, gps, _) in datasets.items():
        a, b = predictions[name]["frozen"], predictions[name]["contrastive"]
        x, y = ev.haversine_m(a, gps), ev.haversine_m(b, gps)
        errors.append(np.stack([x, y]))
        report[name] = summary(x, y)
        with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "latitude", "longitude", "frozen_latitude",
                        "frozen_longitude", "frozen_error_m", "contrastive_latitude",
                        "contrastive_longitude", "contrastive_error_m", "delta_m"])
            for i, row in enumerate(rows):
                w.writerow([row["image_path"], *gps[i], *a[i], x[i], *b[i], y[i], y[i] - x[i]])
    report["combined"] = summary(*np.concatenate(errors, axis=1))
    result = json.dumps(report, indent=2, allow_nan=False)
    (OUT / "metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


def summary(x, y):
    return dict(frozen=ev.stats(x), contrastive=ev.stats(y),
                mean_delta_m=float((y - x).mean()), improved=int((y < x).sum()),
                worsened=int((y > x).sum()), unchanged=int((x == y).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--test-root", type=Path, default=ROOT.parent / "output/external_tests")
    parser.add_argument("--stage", choices=["prepare", "train", "evaluate", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(6)
    if args.stage in ("prepare", "all"):
        prepare(args.device)
    if args.stage in ("train", "all"):
        train(args.device)
    if args.stage in ("evaluate", "all"):
        evaluate(args.device, args.test_root)
