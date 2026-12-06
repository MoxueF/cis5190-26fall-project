"""Pack the inputs of the inference-time-scaling study into a few files < 400 MB.

The study itself runs on a separate 2-vCPU Linux box (a stand-in for the CPU
leaderboard backend).  That box cannot read the 505 MB checkpoints or thousands
of loose images, so this script writes compact copies of exactly what it needs:

* the fine-tuned tail (last DINOv2 block, final LayerNorm, SALAD) and the KRR
  head of the frozen / triplet / contrastive 48-view checkpoints, plus a
  bit-level check that the remaining 11 blocks equal the public SALAD weights;
* the 4,531 training views as the uint8 224x224 tensors the encoder sees;
* both external test sets as the uint8 224x224 tensors used by
  scripts/evaluate_triplet.py, and the original 2026 JPEGs;
* the 400 full-resolution course starter photos as 224x224 tensors, decoded
  normally and with JPEG draft mode (to price fast decoding on the backend).

Run from the repository root (CPU only, about six minutes, ~2.2 GB written):

    .\\.venv\\Scripts\\python.exe scripts\\inference_scaling\\pack_for_cloud.py

Add e.g. ``--stages starter_set`` to redo a single stage.

Nothing outside outputs/inference_scaling/pack/ is created or modified.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import tarfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import preprocess  # noqa: E402

CHECKPOINTS = {
    "frozen": "outputs/joint_20261205_48/model.pth",
    "triplet": "outputs/triplet_48/model.pth",
    "contrastive": "outputs/contrastive_48/model.pth",
}
TAIL = (
    "encoder.backbone.model.blocks.11.",
    "encoder.backbone.model.norm.",
    "encoder.aggregator.",
)
HEAD = (
    "reference_features",
    "coefficients",
    "targets",
    "origin_degrees",
    "meters_per_degree",
    "kernel_width",
)
TEST_SETS = {"2026-12_asasun287": 1140, "2025-12_tianyi": 1907}
ORIGINALS = ("2026-12_asasun287",)  # the 2025 originals are already packed upstream
PART_BYTES = 230_000_000
TAR_BYTES = 190_000_000
YAW_COUNT = 16
STAGES = ("weights", "training_views", "test_sets", "starter_set")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack_weights(out, report):
    base = torch.load(
        ROOT / "checkpoints/dino_salad.ckpt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    report["pretrained_sha256"] = sha256(ROOT / "checkpoints/dino_salad.ckpt")
    for name, relative in CHECKPOINTS.items():
        path = ROOT / relative
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        info = {"path": relative, "sha256": sha256(path), "bytes": path.stat().st_size}
        trunk_diff, tail_changed, tail = {}, 0, {}
        for key, value in state.items():
            if not key.startswith("encoder."):
                continue
            reference = base[key.removeprefix("encoder.")]
            same = value.shape == reference.shape and torch.equal(value, reference)
            if key.startswith(TAIL):
                tail[key] = value.clone()
                tail_changed += not same
            elif not same:
                trunk_diff[key] = value.clone()
        info["encoder_keys"] = sum(k.startswith("encoder.") for k in state)
        info["tail_keys"] = len(tail)
        info["tail_keys_changed"] = int(tail_changed)
        info["trunk_identical_to_pretrained"] = not trunk_diff
        info["trunk_keys_changed"] = sorted(trunk_diff)
        head = {key: state[key].clone() for key in HEAD}
        info["references"] = len(head["reference_features"])
        info["kernel_width"] = float(head["kernel_width"])
        torch.save({"tail": tail, "head": head}, out / f"weights_{name}.pt")
        if trunk_diff:  # unexpected: keep the differing tensors so nothing is lost
            torch.save(trunk_diff, out / f"trunk_diff_{name}.pt")
        report["checkpoints"][name] = info
        print(f"weights {name}: trunk identical = {not trunk_diff}", flush=True)


def write_parts(out, stem, total, batches):
    """Stream uint8 [N, 3, 224, 224] batches into .npy parts below PART_BYTES."""
    per_part = max(1, PART_BYTES // (3 * 224 * 224))
    parts = math.ceil(total / per_part)
    per_part = math.ceil(total / parts)
    names, offset, handle = [], 0, None
    for pixels in batches:
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape[1:] != (3, 224, 224):
            raise ValueError(f"Unexpected batch {pixels.dtype} {pixels.shape}")
        while len(pixels):
            index, inside = divmod(offset, per_part)
            if inside == 0:
                if handle is not None:
                    handle.flush()
                size = min(per_part, total - offset)
                names.append(f"{stem}_part{index}.npy")
                handle = np.lib.format.open_memmap(
                    out / names[-1], mode="w+", dtype=np.uint8, shape=(size, 3, 224, 224)
                )
            take = min(len(pixels), per_part - inside)
            handle[inside : inside + take] = pixels[:take]
            pixels = pixels[take:]
            offset += take
    if handle is not None:
        handle.flush()
        del handle
    if offset != total:
        raise ValueError(f"{stem}: expected {total} images, wrote {offset}")
    return names


def pack_training_views(out, report):
    samples = preprocess.load_samples(ROOT / "data/train.csv")
    counts = [preprocess.view_count(sample, YAW_COUNT) for sample in samples]
    total = sum(counts)
    with (out / "train_views.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "view", "source", "contributor", "image_path", "image_type",
            "latitude", "longitude", "yaw_deg", "pitch_deg",
        ])
        view = 0
        for source, (sample, count) in enumerate(zip(samples, counts)):
            relative = Path(os.path.relpath(sample.image_path, ROOT / "data")).as_posix()
            for local in range(count):
                yaw = pitch = ""
                if sample.image_type == "panorama":
                    yaw = (local // len(preprocess.PITCH_ANGLES)) * 360.0 / YAW_COUNT
                    pitch = preprocess.PITCH_ANGLES[local % len(preprocess.PITCH_ANGLES)]
                writer.writerow([
                    view, source, sample.contributor, relative, sample.image_type,
                    repr(sample.latitude), repr(sample.longitude), yaw, pitch,
                ])
                view += 1

    def batches():
        done = 0
        for pixels, _ in preprocess.training_batches(samples, 48, YAW_COUNT):
            yield pixels.numpy()
            if (done + len(pixels)) // 500 != done // 500:
                print(f"training views {done + len(pixels)}/{total}", flush=True)
            done += len(pixels)

    names = write_parts(out, "train_views_224", total, batches())
    report["training"] = {
        "manifest_sha256": sha256(ROOT / "data/train.csv"),
        "originals": len(samples),
        "views": total,
        "yaw_count": YAW_COUNT,
        "files": names,
    }


def prepare_test(path):
    sample = preprocess.Sample("test", path, "photo", 0.0, 0.0)
    return next(preprocess._views(sample)).transpose(2, 0, 1)


def pack_test_sets(out, report, test_root):
    for name, count in TEST_SETS.items():
        folder = test_root / name
        with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != count:
            raise ValueError(f"{name}: expected {count} rows, found {len(rows)}")
        paths = [folder / row["image_path"] for row in rows]
        (out / f"test_{name}_metadata.csv").write_bytes(
            (folder / "metadata.csv").read_bytes()
        )

        def batches(paths=paths, name=name):
            with ThreadPoolExecutor(5) as pool:
                for start in range(0, len(paths), 64):
                    yield np.stack(list(pool.map(prepare_test, paths[start : start + 64])))
                    if start % 512 == 0:
                        print(f"{name} {start}/{len(paths)}", flush=True)

        info = {
            "rows": count,
            "files": write_parts(out, f"test_{name}_224", count, batches()),
            "originals": [],
        }
        if name in ORIGINALS:
            archive, used, index = None, 0, 0
            for row, path in zip(rows, paths):
                size = path.stat().st_size
                if archive is None or used + size > TAR_BYTES:
                    if archive is not None:
                        archive.close()
                    info["originals"].append(f"test_{name}_originals_part{index}.tar")
                    archive = tarfile.open(out / info["originals"][-1], "w")
                    used, index = 0, index + 1
                archive.add(path, arcname=row["image_path"], recursive=False)
                used += size
            if archive is not None:
                archive.close()
        report["tests"][name] = info


def prepare_draft(path):
    """Like prepare_test, but lets libjpeg downscale while decoding."""
    with preprocess.Image.open(path) as raw:
        raw.draft("RGB", (448, 448))
        rgb = preprocess.ImageOps.exif_transpose(raw).convert("RGB")
        small = rgb.resize(preprocess.IMAGE_SIZE, preprocess.Image.Resampling.BICUBIC)
    return np.asarray(small).transpose(2, 0, 1)


def pack_starter_set(out, report, folder):
    with (folder / "metadata.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    paths = [folder / row["file_name"] for row in rows]
    info = {"rows": len(rows), "folder": str(folder)}
    with (out / "test_starter_metadata.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["image_path", "latitude", "longitude", "width", "height", "orientation"]
        )
        for row, path in zip(rows, paths):
            with preprocess.Image.open(path) as raw:
                size, orientation = raw.size, raw.getexif().get(274, 1)
            writer.writerow(
                [row["file_name"], row["Latitude"], row["Longitude"], *size, orientation]
            )
    for label, loader in (("224", prepare_test), ("224draft", prepare_draft)):

        def batches(loader=loader, label=label):
            with ThreadPoolExecutor(5) as pool:
                for start in range(0, len(paths), 40):
                    yield np.stack(list(pool.map(loader, paths[start : start + 40])))
                    print(f"starter {label} {start}/{len(paths)}", flush=True)

        tick = time.time()
        info[f"files_{label}"] = write_parts(
            out, f"test_starter_{label}", len(paths), batches()
        )
        info[f"seconds_{label}_5_threads"] = time.time() - tick
    report["tests"]["starter"] = info


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/inference_scaling/pack"
    )
    parser.add_argument(
        "--test-root", type=Path, default=ROOT.parent / "output/external_tests"
    )
    parser.add_argument(
        "--starter", type=Path, default=ROOT.parent / "Proj A Template/train"
    )
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    done = out / "PACK_DONE.json"
    previous = json.loads(done.read_text(encoding="utf-8")) if done.is_file() else {}
    done.unlink(missing_ok=True)
    started = time.time()
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": preprocess.Image.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoints": previous.get("checkpoints", {}),
        "tests": previous.get("tests", {}),
        "errors": {
            stage: error
            for stage, error in previous.get("errors", {}).items()
            if stage not in args.stages
        },
    }
    for key in ("pretrained_sha256", "training"):
        if key in previous:
            report[key] = previous[key]
    stages = {
        "weights": lambda: pack_weights(out, report),
        "training_views": lambda: pack_training_views(out, report),
        "test_sets": lambda: pack_test_sets(out, report, args.test_root),
        "starter_set": lambda: pack_starter_set(out, report, args.starter),
    }
    for stage in args.stages:
        run = stages[stage]
        tick = time.time()
        try:
            run()
        except Exception:  # keep going so one missing input does not block the rest
            report["errors"][stage] = traceback.format_exc()
            print(f"FAILED {stage}\n{report['errors'][stage]}", flush=True)
        print(f"{stage}: {time.time() - tick:.0f} s", flush=True)
    report["files"] = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(out.iterdir())
        if path.is_file()
    }
    report["seconds"] = time.time() - started
    done.write_text(json.dumps(report, indent=2), encoding="utf-8")
    size = sum(item["bytes"] for item in report["files"].values()) / 1e9
    status = "with errors, see above" if report["errors"] else "OK"
    print(f"Pack finished ({status}): {len(report['files'])} files, {size:.2f} GB in {out}")


if __name__ == "__main__":
    main()
