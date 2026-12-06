"""Cache SALAD descriptors of all three models for packed image sets and TTA views.

    python its_extract.py --pack <pack dir> --pretrained dino_salad.ckpt --out <cache> \
        --sets 2026 2025 starter --views orig hflip

The 11 shared DINOv2 blocks run once per image and view; every model then adds
its own last block + SALAD.  Output: <cache>/desc/<set>__<view>__<model>.npy
(float32 [N, 8448]).  ``--save-tokens`` additionally stores the block-11 inputs
of the training views (float16) for hold-out fine-tuning.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from its_lib import MODELS, VIEWS, Pack, build_shared, normalize_pixels
from its_lib import CACHE, PACK, PRETRAINED  # noqa: E402,F401


def pixels_of(pack, name):
    if name == "train":
        return pack.train_pixels()
    if name == "starter_draft":
        return pack.test_pixels("starter", draft=True)
    return pack.test_pixels(name)


@torch.inference_mode()
def local_features(tail, tokens):
    """SALAD's 128-d per-patch features (L2-normalised), [B, patches, 128]."""
    side = math.isqrt(tokens.shape[1] - 1)
    patches = tokens[:, 1:].transpose(1, 2).reshape(-1, tokens.shape[2], side, side)
    local = tail.aggregator.cluster_features(patches).flatten(2).transpose(1, 2)
    return torch.nn.functional.normalize(local.float(), dim=2)


def extract(net, pixels, view, precision="fp32", batch=16, tokens_out=None, log=None,
            resolution=224, local_out=None, local_model="contrastive"):
    names = list(net.tails.keys())
    out = {n: np.empty((len(pixels), 8448), dtype=np.float32) for n in names}
    tick = time.time()
    for start in range(0, len(pixels), batch):
        chunk = torch.from_numpy(np.ascontiguousarray(pixels[start : start + batch]))
        images = normalize_pixels(VIEWS[view](chunk.to(torch.float32)), resolution)
        if precision == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                tokens = net.trunk(images)
                parts = {n: net.tails[n].norm(net.tails[n].block(tokens)) for n in names}
            desc = {n: net.tails[n].pool(parts[n].float()) for n in names}
        else:
            tokens = net.trunk(images)
            parts = {n: net.tails[n].norm(net.tails[n].block(tokens)) for n in names}
            desc = {n: net.tails[n].pool(parts[n]) for n in names}
        if local_out is not None:
            local = local_features(net.tails[local_model], parts[local_model].float())
            local_out[start : start + len(chunk)] = local.to(torch.float16).numpy()
        if tokens_out is not None:
            tokens_out[start : start + len(chunk)] = tokens.to(torch.float16).numpy()
        for n in names:
            out[n][start : start + len(chunk)] = desc[n].numpy()
        done = start + len(chunk)
        if log and (done // 400 != start // 400 or done == len(pixels)):
            rate = done / (time.time() - tick)
            log(f"  {done}/{len(pixels)}  {rate:.2f} img/s")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--sets", nargs="+", default=["2026", "2025", "starter"])
    parser.add_argument("--views", nargs="+", default=["orig"], choices=list(VIEWS))
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--subset", type=Path, help="npz with one index array per set")
    parser.add_argument("--resolution", type=int, default=224, help="multiple of 14")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--save-tokens", action="store_true")
    parser.add_argument("--no-local", action="store_true", help="skip per-patch features")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    pack = Pack(args.pack)
    net = build_shared(pack, args.pretrained, args.models)
    desc_dir = args.out / "desc"
    desc_dir.mkdir(parents=True, exist_ok=True)
    subset = np.load(args.subset) if args.subset else {}
    suffix = "" if args.resolution == 224 else f"@r{args.resolution}"
    suffix += "" if args.precision == "fp32" else "@" + args.precision
    for name in args.sets:
        pixels = pixels_of(pack, name)
        if name in subset:
            pixels = pixels[np.sort(subset[name])]
        for view in args.views:
            target = desc_dir / f"{name}__{view}{suffix}__{args.models[-1]}.npy"
            if target.exists():
                print(f"skip {name} {view}{suffix} (cached)", flush=True)
                continue
            tokens_out = None
            if args.save_tokens and name == "train" and view == "orig":
                tokens_out = np.lib.format.open_memmap(
                    args.out / "train_tokens_fp16.npy",
                    mode="w+",
                    dtype=np.float16,
                    shape=(len(pixels), 257, 768),
                )
            local_out = None
            if view == "orig" and "contrastive" in args.models and not args.no_local:
                side = args.resolution // 14
                local_out = np.lib.format.open_memmap(
                    args.out / f"local__{name}{suffix}.npy", mode="w+", dtype=np.float16,
                    shape=(len(pixels), side * side, 128),
                )
            print(f"{name} {view}{suffix}: {len(pixels)} images", flush=True)
            out = extract(
                net, pixels, view, args.precision, args.batch, tokens_out,
                log=lambda m: print(m, flush=True), resolution=args.resolution,
                local_out=local_out,
            )
            if local_out is not None:
                local_out.flush()
            if tokens_out is not None:
                tokens_out.flush()
            for model, values in out.items():
                np.save(desc_dir / f"{name}__{view}{suffix}__{model}.npy", values)


if __name__ == "__main__":
    main()
