"""CPU latency benchmark for the DINOv2 + SALAD + KRR submission.

    python bench_cpu.py --submission <dir with model.py/model.pth> --images <dir> --out bench.json

Reports stage timings, a batch-size x thread sweep and precision variants.
Only latency is measured here; accuracy of each variant is evaluated elsewhere.
"""

import argparse
import importlib.util
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def timed(fn, repeat=1):
    best = float("inf")
    for _ in range(repeat):
        tick = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - tick)
    return best, out


@torch.inference_mode()
def stage_times(model, pixels, batch, mode="fp32"):
    """Seconds per image for each stage, averaged over all batches after one warm-up."""
    enc = model.encoder
    totals = dict(normalize=0.0, backbone=0.0, salad=0.0, krr=0.0)

    def run(chunk, record):
        t0 = time.perf_counter()
        x = chunk.to(dtype=torch.float32)
        x = ((x / 255 - model._rgb_mean) / model._rgb_std).contiguous()
        t1 = time.perf_counter()
        if mode == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                tokens = enc.backbone["model"](x)
            t2 = time.perf_counter()
            desc = enc.aggregator(tokens.float())
        else:
            tokens = enc.backbone["model"](x)
            t2 = time.perf_counter()
            desc = enc.aggregator(tokens)
        t3 = time.perf_counter()
        out = model.predict_descriptors(desc)
        t4 = time.perf_counter()
        if record:
            for key, value in zip(totals, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                totals[key] += value
        return out

    run(pixels[:batch], False)
    count = 0
    for chunk in pixels.split(batch):
        run(chunk, True)
        count += len(chunk)
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sections", nargs="+", default=["load", "stages", "sweep", "precision"])
    args = parser.parse_args()

    report = {
        "machine": {
            "platform": platform.platform(),
            "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), ""),
            "logical_cpus": os.cpu_count(),
            "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
            "torch": torch.__version__,
            "mkldnn": torch.backends.mkldnn.is_available(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        }
    }
    pre = load_module(args.submission / "preprocess.py", "bench_pre")
    paths = sorted(args.images.glob("*.jpg"))[:: max(1, len(list(args.images.glob("*.jpg"))) // args.count)][: args.count]
    t, images = timed(lambda: [pre.load_image(p, draft=None) for p in paths])
    report["decode_ms_per_image_single_thread"] = 1e3 * t / len(paths)
    pixels = torch.from_numpy(np.stack(images))

    # --- model construction and weight loading, as eval_project_a.py does it ---
    t_import, mod = timed(lambda: load_module(args.submission / "model.py", "bench_model"))
    t_init, model = timed(lambda: mod.Model(weights_path="__no_weights__.pth"))
    t_read, state = timed(lambda: torch.load(args.submission / "model.pth", map_location="cpu"))
    target = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in target and target[k].shape == v.shape}
    t_assign, _ = timed(lambda: model.load_state_dict(filtered, strict=False))
    model.eval()
    del state, filtered, target
    report["load"] = {
        "import_model_py_s": t_import,
        "construct_model_s": t_init,
        "torch_load_s": t_read,
        "load_state_dict_s": t_assign,
        "rss_after_load_mb": rss_mb(),
        "model_pth_mb": (args.submission / "model.pth").stat().st_size / 1e6,
        "default_threads": torch.get_num_threads(),
    }
    print(json.dumps(report["load"]), flush=True)

    if "stages" in args.sections:
        report["stages_ms_per_image"] = {}
        for threads in (1, 2):
            torch.set_num_threads(threads)
            s = stage_times(model, pixels, 8)
            report["stages_ms_per_image"][f"threads{threads}_batch8"] = {k: 1e3 * v for k, v in s.items()}
            print(threads, report["stages_ms_per_image"][f"threads{threads}_batch8"], flush=True)

    if "sweep" in args.sections:
        report["sweep_images_per_s"] = {}
        for threads in (1, 2, 4, 6):
            torch.set_num_threads(threads)
            for batch in (1, 4, 8, 16, 32):
                if threads > 2 and batch != 8:
                    continue
                n = len(pixels) if threads > 1 else len(pixels) // 2
                model.predict(pixels[:batch])
                t, _ = timed(lambda: torch.cat([model.predict(c) for c in pixels[:n].split(batch)]))
                report["sweep_images_per_s"][f"threads{threads}_batch{batch}"] = n / t
                print(f"threads {threads} batch {batch}: {n / t:.2f} img/s ({1e3 * t / n:.1f} ms)", flush=True)

    if "precision" in args.sections:
        torch.set_num_threads(2)
        base = model.encode(pixels)
        variants = {}
        s = stage_times(model, pixels, 8, "fp32")
        variants["fp32"] = {"ms_per_image": 1e3 * sum(s.values()), "min_cosine_to_fp32": 1.0}
        # bfloat16 autocast on the transformer (SALAD/KRR stay fp32)
        s = stage_times(model, pixels, 8, "bf16")
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            x = ((pixels.float() / 255 - model._rgb_mean) / model._rgb_std).contiguous()
            tok = torch.cat([model.encoder.backbone["model"](c) for c in x.split(8)])
        with torch.inference_mode():
            d = model.encoder.aggregator(tok.float())
        variants["bf16_autocast"] = {
            "ms_per_image": 1e3 * sum(s.values()),
            "min_cosine_to_fp32": float((d * base).sum(1).min()),
            "mean_cosine_to_fp32": float((d * base).sum(1).mean()),
        }
        print(variants, flush=True)
        # dynamic int8 quantisation of every nn.Linear in the transformer
        import copy
        q = copy.deepcopy(model)
        q.encoder.backbone["model"] = torch.ao.quantization.quantize_dynamic(
            q.encoder.backbone["model"], {torch.nn.Linear}, dtype=torch.qint8
        )
        s = stage_times(q, pixels, 8, "fp32")
        d = q.encode(pixels)
        variants["int8_dynamic_linear"] = {
            "ms_per_image": 1e3 * sum(s.values()),
            "min_cosine_to_fp32": float((d * base).sum(1).min()),
            "mean_cosine_to_fp32": float((d * base).sum(1).mean()),
        }
        del q
        print(variants["int8_dynamic_linear"], flush=True)
        # no_grad instead of inference_mode (sanity: should be the same speed)
        with torch.no_grad():
            enc = model.encoder
            x = ((pixels.float() / 255 - model._rgb_mean) / model._rgb_std).contiguous()
            enc(x[:8])
            t, _ = timed(lambda: [enc(c) for c in x.split(8)])
        variants["fp32_no_grad_encoder_only"] = {"ms_per_image": 1e3 * t / len(x)}
        report["precision_threads2_batch8"] = variants

    report["peak_rss_mb"] = rss_mb()
    args.out.write_text(json.dumps(report, indent=2))
    print("peak RSS MB", report["peak_rss_mb"])


if __name__ == "__main__":
    main()
