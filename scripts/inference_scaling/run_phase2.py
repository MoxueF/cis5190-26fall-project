"""Phase 2: localisation heads on cached descriptors (no extra encoder passes).

    python run_phase2.py --pack <pack> --cache <cache> --out <results dir> --stage cv test

``cv`` holds out groups of training phone photos (5 m single-link clusters,
five folds) and predicts them from the remaining references.  For the frozen
model this is a clean validation; for fine-tuned models the held-out photos
were seen during metric learning, so their CV numbers are optimistic.
``test`` evaluates the same methods on the external sets.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

import its_head as H
from its_lib import MODELS, Pack, haversine_m, metrics
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

WIDTHS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.05)
RIDGES = (0.1, 0.3, 1.0, 3.0, 10.0)


def registry():
    """(id, family, callable(S, bank) -> xy).  Cheap variants of one similarity matrix."""
    methods = []
    for h, r in itertools.product(WIDTHS, RIDGES):
        methods.append((f"krr_h{h}_r{r}", "krr", lambda S, b, h=h, r=r: H.krr(S, b, h, r)))
    for h in WIDTHS:
        methods.append((f"krr_h{h}_r1.0_uniform", "krr-uniform",
                        lambda S, b, h=h: H.krr(S, b, h, 1.0, "uniform")))
        methods.append((f"nw_h{h}", "nadaraya-watson", lambda S, b, h=h: H.nadaraya_watson(S, b, h)))
    methods.append(("top1", "retrieval", H.top1))
    for k, tau in itertools.product((3, 5, 10, 20), (0.01, 0.02, 0.05)):
        methods.append((f"topk_k{k}_t{tau}", "retrieval",
                        lambda S, b, k=k, tau=tau: H.topk_softmax(S, b, k, tau, True)))
    methods.append(("topk_k10_t0.02_views", "retrieval",
                    lambda S, b: H.topk_softmax(S, b, 10, 0.02, False)))
    for k in (5, 10, 20):
        methods.append((f"geomedian_k{k}_t0.02", "geometric-median",
                        lambda S, b, k=k: H.geometric_median(S, b, k, 0.02, True)))
    for k, radius, tau in itertools.product((10, 20, 50), (15.0, 25.0, 40.0), (0.01, 0.02, 0.05)):
        methods.append((f"cluster_k{k}_r{radius:.0f}_t{tau}", "cluster-vote",
                        lambda S, b, k=k, radius=radius, tau=tau: H.cluster_vote(S, b, k, tau, radius, True)))
    for radius in (25.0, 40.0):
        methods.append((f"cluster_k20_r{radius:.0f}_t0.02_innerkrr", "cluster-vote",
                        lambda S, b, radius=radius: H.cluster_vote(S, b, 20, 0.02, radius, True, "krr")))
        methods.append((f"cluster_k20_r{radius:.0f}_t0.02_views", "cluster-vote",
                        lambda S, b, radius=radius: H.cluster_vote(S, b, 20, 0.02, radius, False)))
    for k, h in itertools.product((50, 100, 200), (0.01, 0.02)):
        methods.append((f"localkrr_k{k}_h{h}", "local-krr",
                        lambda S, b, k=k, h=h: H.local_krr(S, b, k, h, 1.0)))
    return methods


def composites(pred, S, bank):
    """Fusions built from already computed predictions (and the same S)."""
    out = {}
    sets = {
        "mk_mean_h.01-.02-.03": (0.01, 0.02, 0.03),
        "mk_mean_h.005-.05_all": WIDTHS,
        "mk_mean_h.02-.05": (0.02, 0.05),
        "mk_mean_h.005-.02": (0.005, 0.02),
    }
    for name, widths in sets.items():
        out[name] = np.mean([pred[f"krr_h{h}_r1.0"] for h in widths], axis=0)
        out[name.replace("mean", "median")] = np.median([pred[f"krr_h{h}_r1.0"] for h in widths], axis=0)
    base = pred["krr_h0.02_r1.0"]
    out["hyb_krr+topk5"] = (base + pred["topk_k5_t0.02"]) / 2
    out["hyb_krr+cluster_k20_r25"] = (base + pred["cluster_k20_r25_t0.02"]) / 2
    out["hyb_median5"] = np.median(
        [base, pred["krr_h0.01_r1.0"], pred["krr_h0.05_r1.0"], pred["topk_k5_t0.02"],
         pred["cluster_k20_r25_t0.02"]], axis=0)
    for k, radius, tau in itertools.product((20, 50), (25.0, 40.0), (0.02, 0.05)):
        for scale in (1.0, 2.0):
            gated, _ = H.cluster_gate(S, bank, base, k, tau, radius, True, radius * scale)
            out[f"gate_krr_k{k}_r{radius:.0f}_t{tau}_lim{scale:g}x"] = gated
    # agreement gate: trust KRR when it agrees with source-level top-5, else take the cluster vote
    disagreement = np.linalg.norm(base - pred["topk_k5_t0.02"], axis=1)
    for limit in (10.0, 20.0, 40.0):
        out[f"agree_krr_else_cluster_lim{limit:.0f}"] = np.where(
            (disagreement > limit)[:, None], pred["cluster_k20_r25_t0.02"], base)
    return out


def photo_folds(table, folds=5, radius=5.0):
    """Group training phone photos into location clusters and split the groups."""
    source, is_photo, gps = table["source"], table["is_photo"], table["gps"]
    rows = np.flatnonzero(is_photo)
    scale = np.array([111_194.9, 111_194.9 * np.cos(np.radians(gps[:, 0].mean()))])
    labels = fcluster(linkage((gps[rows] - gps[rows].mean(0)) * scale, "single"), radius, "distance")
    order = np.argsort(-np.bincount(labels)[1:], kind="stable") + 1  # big groups first
    load, assign = np.zeros(folds), {}
    for group in order:
        fold = int(load.argmin())
        assign[group] = fold
        load[fold] += (labels == group).sum()
    fold_of = np.array([assign[g] for g in labels])
    return [rows[fold_of == f] for f in range(folds)], labels


def run_methods(S, bank, log=None):
    pred = {}
    for name, _, fn in registry():
        pred[name] = fn(S, bank)
    pred.update(composites(pred, S, bank))
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pack", type=Path, default=PACK)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=RESULTS / "phase2")
    parser.add_argument("--stage", nargs="+", default=["cv", "test"])
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--sets", nargs="+", default=["2026", "2025", "starter"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pack = Pack(args.pack)
    table = pack.train_table()
    family = {name: fam for name, fam, _ in registry()}
    rows = []
    for model in args.models:
        head = pack.weights(model)["head"]
        bank = H.Bank(head["reference_features"].numpy(), table["gps"], table["source"])
        tick = time.time()
        bank.gram()
        # the packed coefficients must be reproduced by this implementation
        mine = bank.coef(0.02, 1.0)
        drift = float(np.abs(mine - head["coefficients"].numpy()).max())
        print(f"{model}: gram {time.time() - tick:.0f}s, max |coef - packed| = {drift:.2e}", flush=True)
        errors = {}
        if "cv" in args.stage:
            folds, _ = photo_folds(table)
            pred_all, truth, index = {}, [], []
            for held in folds:
                keep = np.setdiff1d(np.arange(len(table["source"])), held)
                db = bank.subset(keep)
                S = bank.gram()[np.ix_(held, keep)]
                pred = run_methods(S, db)
                for name, xy in pred.items():
                    pred_all.setdefault(name, []).append(bank.geo.to_gps(xy))
                truth.append(table["gps"][held])
                index.append(held)
                print(f"  {model} cv fold done ({len(held)} photos) {time.time() - tick:.0f}s", flush=True)
            truth = np.concatenate(truth)
            for name, parts in pred_all.items():
                err = haversine_m(np.concatenate(parts), truth)
                errors[("cv", name)] = err
                rows.append({"model": model, "set": "cv", "method": name,
                             "family": family.get(name, "fusion"), **metrics(err)})
            np.save(args.out / f"cv_index_{model}.npy", np.concatenate(index))
        if "test" in args.stage:
            combined = {}
            for name_set in args.sets:
                path = args.cache / "desc" / f"{name_set}__orig__{model}.npy"
                if not path.exists():
                    print(f"  missing {path.name}", flush=True)
                    continue
                gps = pack.test_gps(name_set)
                S = bank.similarity(np.load(path))
                pred = run_methods(S, bank)
                for name, xy in pred.items():
                    err = haversine_m(bank.geo.to_gps(xy), gps)
                    errors[(name_set, name)] = err
                    if name_set in ("2026", "2025"):
                        combined.setdefault(name, []).append(err)
                    rows.append({"model": model, "set": name_set, "method": name,
                                 "family": family.get(name, "fusion"), **metrics(err)})
                print(f"  {model} {name_set} done {time.time() - tick:.0f}s", flush=True)
            for name, parts in combined.items():
                if len(parts) == 2:
                    rows.append({"model": model, "set": "combined", "method": name,
                                 "family": family.get(name, "fusion"),
                                 **metrics(np.concatenate(parts))})
        np.savez_compressed(
            args.out / f"errors_{model}_{'-'.join(args.stage)}.npz",
            **{f"{s}|{m}": e.astype(np.float32) for (s, m), e in errors.items()},
        )
        pd.DataFrame(rows).to_csv(args.out / f"phase2_{'-'.join(args.stage)}.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
