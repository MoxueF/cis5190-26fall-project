"""Assemble a leaderboard submission (model.py, preprocess.py, model.pth).

Run from the repository root after pack_for_cloud.py:

    python scripts/inference_scaling/build_submission.py

The fine-tuned encoder comes from --checkpoint and the reference bank from the
team's own packed 224x224 training views; no other images enter the model.
One bank is stored per encoder input size (224 reuses the checkpoint's stored
references, larger sizes are encoded here; a GPU takes about a minute).
Nothing is submitted anywhere and no existing file is overwritten: everything
is written to --out.
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stack(folder, names):
    return np.concatenate([np.load(folder / name, mmap_mode="r") for name in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/contrastive_48/model.pth")
    parser.add_argument("--pack", type=Path, default=ROOT / "outputs/inference_scaling/pack")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/inference_scaling/submission")
    parser.add_argument("--template", type=Path, default=HERE / "submission")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[224, 322, 448],
                        help="encoder input sides (multiples of 14), cheapest first")
    parser.add_argument("--bank", action="append", default=[], metavar="SIDE=FILE.npy",
                        help="use precomputed [N, 8448] descriptors for one side (testing)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if any(side % 14 for side in args.resolutions) or args.resolutions != sorted(args.resolutions):
        parser.error("--resolutions must be ascending multiples of 14")
    info = json.loads((args.pack / "PACK_DONE.json").read_text(encoding="utf-8"))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with (args.pack / "train_views.csv").open(encoding="utf-8") as stream:
        source = torch.tensor([int(row["source"]) for row in csv.DictReader(stream)])
    count = len(state["reference_features"])
    if len(source) != count:
        raise ValueError("Pack and checkpoint disagree on the number of training views")

    # model.py with the build constants filled in
    rows = (args.template / "model.py").read_text(encoding="utf-8").splitlines()
    constants = {"REFERENCES": str(count), "RESOLUTIONS": repr(tuple(args.resolutions))}
    for name, value in constants.items():
        lines = [i for i, line in enumerate(rows) if line.startswith(f"{name} = ")]
        if len(lines) != 1:
            raise ValueError(f"Template must define {name} exactly once")
        comment = rows[lines[0]].partition("#")[2]
        rows[lines[0]] = f"{name} = {value}" + (f"  #{comment}" if comment else "")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model.py").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (args.out / "preprocess.py").write_text(
        (args.template / "preprocess.py").read_text(encoding="utf-8"), encoding="utf-8"
    )

    module = load_module(args.out / "model.py", "submission_model")
    net = module.Model()
    encoder = {k: v for k, v in state.items() if k.startswith("encoder.")}
    net.load_state_dict(encoder, strict=False)
    net.to(args.device)
    given = dict(item.split("=", 1) for item in args.bank)
    final = dict(encoder)
    tick = time.time()
    for side in args.resolutions:
        if str(side) in given:
            features = torch.from_numpy(np.load(given[str(side)]))
        elif side == 224:
            features = state["reference_features"]
        else:
            pixels = stack(args.pack, info["training"]["files"])
            parts = []
            for start in range(0, len(pixels), 32):
                chunk = torch.from_numpy(np.ascontiguousarray(pixels[start : start + 32]))
                parts.append(net.describe(chunk.to(args.device), side).cpu())
                if start % 640 == 0:
                    print(f"bank {side}: {start}/{len(pixels)}", flush=True)
            features = torch.cat(parts)
        if features.shape != (count, module.FEATURE_DIM):
            raise ValueError(f"Bank {side} has shape {tuple(features.shape)}")
        final[f"reference_features_{side}"] = features.to(torch.float16)
    print(f"banks ready in {time.time() - tick:.0f} s", flush=True)
    final.update({
        "reference_xy": state["targets"][:, :2].contiguous(),
        "reference_source": source,
        "origin_degrees": state["origin_degrees"],
        "meters_per_degree": state["meters_per_degree"],
    })
    torch.save(final, args.out / "model.pth")

    # reload exactly as eval_project_a.py does and predict a few photos
    check = load_module(args.out / "model.py", "submission_check")
    fresh = check.Model(weights_path="__no_weights__.pth")
    target = fresh.state_dict()
    loaded = torch.load(args.out / "model.pth", map_location="cpu")
    kept = {k: v for k, v in loaded.items() if k in target and target[k].shape == v.shape}
    if set(kept) != set(target):
        raise ValueError(f"Course loader would drop: {sorted(set(target) - set(kept))}")
    fresh.load_state_dict(kept, strict=False)
    sample = torch.from_numpy(np.ascontiguousarray(
        stack(args.pack, info["tests"]["2026-12_asasun287"]["files"])[:8]))
    predictions = fresh.predict(list(sample)).tolist()
    summary = {
        "checkpoint": str(args.checkpoint),
        "references": count,
        "resolutions": args.resolutions,
        "head": module.HEAD,
        "model_pth_mb": round((args.out / "model.pth").stat().st_size / 1e6, 1),
        "resolution_chosen_for_this_check": fresh._side,
        "sample_predictions": predictions,
    }
    (args.out / "build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
