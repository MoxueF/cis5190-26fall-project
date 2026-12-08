"""Build the fixed 518 px submission from the TTA study's original training views."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .submission import model
else:
    from submission import model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "outputs/inference_scaling"


def reference_sources(views):
    """Reject other study packs before associating descriptors with camera positions."""
    source = torch.tensor([int(row["source"]) for row in views], dtype=torch.long)
    counts = torch.bincount(source)
    if (len(counts) != 583 or (counts == 48).sum() != 84 or (counts == 1).sum() != 499):
        raise ValueError("Expected 84 panoramas with 48 views each and 499 phone photos")
    for i, row in enumerate(views):
        kind = "panorama" if counts[source[i]] == 48 else "photo"
        if int(row["view"]) != i or row["image_type"] != kind:
            raise ValueError(f"Invalid training view at row {i}")
    return source


@torch.inference_mode()
def build(pack, checkpoint, out, device, batch_size):
    info = json.loads((pack / "PACK_DONE.json").read_text(encoding="utf-8"))
    if "training_views" in info.get("errors", {}):
        raise ValueError("Training view packing failed")
    with (pack / "train_views.csv").open(encoding="utf-8") as stream:
        views = list(csv.DictReader(stream))
    source = reference_sources(views)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    xy = state["targets"][:, :2].contiguous()
    gps = torch.tensor([[float(r["latitude"]), float(r["longitude"])] for r in views],
                       dtype=torch.float64)
    expected = xy / state["meters_per_degree"] + state["origin_degrees"]
    torch.testing.assert_close(gps, expected, rtol=0, atol=1e-9)

    net = model.Model(reference_count=len(source))
    net.encoder.load_state_dict({
        k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")
    })
    net.reference_xy.copy_(xy)
    net.reference_source.copy_(source)
    net.origin_degrees.copy_(state["origin_degrees"])
    net.meters_per_degree.copy_(state["meters_per_degree"])
    net.to(device)
    offset = 0
    for name in info["training"]["files"]:
        pixels = np.load(pack / name, mmap_mode="r")
        for start in range(0, len(pixels), batch_size):
            batch = torch.from_numpy(pixels[start:start + batch_size].copy()).to(device)
            end = offset + len(batch)
            net.reference_features_518[offset:end].copy_(net.describe(batch))
            offset = end
        print(f"Encoded {offset}/{len(source)} reference views", flush=True)
    if offset != len(source) or not net.reference_features_518.isfinite().all():
        raise ValueError("Incomplete or non-finite 518 px reference bank")

    out.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), out / "model.pth")
    for name in ("model.py", "preprocess.py"):
        shutil.copyfile(HERE / "submission" / name, out / name)
    print(f"Saved submission to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/contrastive_48/model.pth")
    parser.add_argument("--pack", type=Path, default=STUDY / "pack")
    parser.add_argument("--out", type=Path, default=STUDY / "submission_518_84p")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if (args.out / "model.pth").resolve() == args.checkpoint.resolve():
        parser.error("Keep the training checkpoint separate from the submission")
    if (args.out / "model.pt").exists():
        parser.error("Choose an output directory without a competing model.pt")
    build(args.pack, args.checkpoint, args.out, args.device, args.batch_size)


if __name__ == "__main__":
    main()
