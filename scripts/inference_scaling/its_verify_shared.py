"""Check that the shared-trunk encoder reproduces the three stand-alone checkpoints."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from its_lib import MODELS, Pack, build_shared, haversine_m, normalize_pixels
from model import Model, SaladEncoder
from its_lib import PACK, PRETRAINED, RESULTS  # noqa: E402,F401


def standalone(pack, pretrained, name):
    base = torch.load(pretrained, map_location="cpu", weights_only=True)
    packed = pack.weights(name)
    state = {"encoder." + k: v for k, v in base.items()}
    state.update(packed["tail"])
    state.update(packed["head"])
    model = Model(encoder=SaladEncoder())
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED)
    parser.add_argument("--saved", type=Path, help="contrastive_48/<set>.csv with paired predictions")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--out", type=Path, default=RESULTS / "bench/verify_shared.json")
    args = parser.parse_args()
    pack = Pack(args.pack)
    n = args.count
    test = torch.from_numpy(np.ascontiguousarray(pack.test_pixels("2026")[:n]))
    train = torch.from_numpy(np.ascontiguousarray(pack.train_pixels()[:n]))
    shared = build_shared(pack, args.pretrained)
    tick = time.perf_counter()
    together = shared(normalize_pixels(test))
    shared_s = time.perf_counter() - tick
    saved = None
    if args.saved:
        with args.saved.open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))[:n]
    report = {"images": n, "shared_three_models_s": shared_s, "models": {}}
    alone_s = 0.0
    for name in MODELS:
        model = standalone(pack, args.pretrained, name)
        tick = time.perf_counter()
        desc = model.encode(test)
        alone_s += time.perf_counter() - tick
        info = {
            "bit_identical": bool(torch.equal(desc, together[name])),
            "max_abs_descriptor_diff": float((desc - together[name]).abs().max()),
        }
        ref = model.encode(train)
        stored = model.reference_features[:n]
        info["max_abs_diff_to_stored_references"] = float((ref - stored).abs().max())
        info["min_cosine_to_stored_references"] = float((ref * stored).sum(1).min())
        if saved:
            pred = model.predict_descriptors(desc).numpy()
            theirs = np.array(
                [[float(r[f"{name}_latitude"]), float(r[f"{name}_longitude"])] for r in saved]
            )
            info["max_shift_vs_saved_prediction_m"] = float(haversine_m(pred, theirs).max())
        report["models"][name] = info
        del model
    report["standalone_three_models_s"] = alone_s
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
