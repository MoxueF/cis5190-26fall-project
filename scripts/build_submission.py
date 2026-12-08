"""Build a fixed 518px submission from the contrastive checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from scripts.finetune import MANIFEST, OUT, fingerprint, reference_samples
from scripts.preprocess import training_batches, view_count
from scripts.train import ROOT
from submission.model import Model
from scripts.validation import training_plan


@torch.inference_mode()
def build(manifest, checkpoint, output, device, batch_size):
    if output.resolve() == checkpoint.resolve():
        raise ValueError("The output must be separate from the training checkpoint")
    samples = reference_samples(manifest)
    view_paths = {}
    view_indices = {}
    counts = None
    training_record_path = checkpoint.parent / "training.json"
    if training_record_path.is_file():
        training_record = json.loads(training_record_path.read_text(encoding="utf-8"))
        if training_record.get("validation"):
            samples, _, counts, view_paths, view_indices = training_plan(
                samples, training_record["validation"]
            )
            if fingerprint(samples) != training_record.get("training_signature"):
                raise ValueError("Training sources changed since the checkpoint was created")
    if counts is None:
        counts = [view_count(sample) for sample in samples]
    counts = torch.tensor(counts)
    reference_count = int(counts.sum().item())
    source = torch.arange(len(samples)).repeat_interleave(counts)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    xy = state["targets"][:, :2].contiguous()
    gps = torch.tensor([(s.latitude, s.longitude) for s in samples], dtype=torch.float64)
    expected = xy / state["meters_per_degree"] + state["origin_degrees"]
    torch.testing.assert_close(expected, gps[source], rtol=0, atol=1e-9)

    net = Model(reference_count=reference_count)
    net.encoder.load_state_dict({
        key.removeprefix("encoder."): value
        for key, value in state.items() if key.startswith("encoder.")
    }, strict=True)
    net.reference_xy.copy_(xy)
    net.reference_source.copy_(source)
    net.meters_per_degree.copy_(state["meters_per_degree"])
    net.origin_degrees.copy_(state["origin_degrees"])
    net.to(device)
    offset = 0
    for pixels, _ in training_batches(samples, batch_size, view_paths, view_indices):
        end = offset + len(pixels)
        net.reference_features_518[offset:end].copy_(net.describe(pixels.to(device)))
        offset = end
        if offset % 640 == 0 or offset == reference_count:
            print(f"Encoded {offset}/{reference_count} reference views", flush=True)
    if offset != reference_count or not net.reference_features_518.isfinite().all():
        raise ValueError("Incomplete or non-finite reference bank")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), output)
    print("Saved", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=OUT / "model.pth")
    parser.add_argument("--output", type=Path, default=ROOT / "submission/model.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    build(args.manifest, args.checkpoint, args.output, args.device, args.batch_size)
