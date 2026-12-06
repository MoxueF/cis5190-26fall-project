"""Local re-ranking: verify the global top-K with SALAD's per-patch features.

    python run_rerank.py [--tag @bf16] [--k 40]

For every query, the K most similar reference views (global descriptor) are
re-scored by mutual-nearest-neighbour matching of 16x16 patch features
(128-d each).  The match score is added to the cosine similarity with weight
``lambda`` before the usual head runs.  Costs no extra encoder pass: the patch
features are a by-product of SALAD pooling.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import its_head as H
from its_eval import Study, summarize
from its_lib import haversine_m
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

C = "contrastive"
HEADS = {"krr": None, "cl20": ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0}),
         "topk5": ("topk", {"k": 5, "tau": 0.02})}


@torch.inference_mode()
def match_scores(query_local, bank_local, index, chunk=8):
    """Sum of cosine over mutual nearest patch pairs.  query [Q,P,D], index [Q,K] -> [Q,K]."""
    out = np.zeros(index.shape, dtype=np.float32)
    count = np.zeros(index.shape, dtype=np.float32)
    for start in range(0, len(index), chunk):
        rows = slice(start, start + chunk)
        q = torch.from_numpy(np.asarray(query_local[rows], dtype=np.float32))
        idx = index[rows]
        flat = np.unique(idx)
        lookup = {v: i for i, v in enumerate(flat)}
        refs = torch.from_numpy(np.asarray(bank_local[flat], dtype=np.float32))
        pos = torch.from_numpy(np.vectorize(lookup.get)(idx))
        c = refs[pos]                                    # [B, K, P, D]
        sim = torch.einsum("bpd,bkqd->bkpq", q, c)       # [B, K, P, P]
        best_q, arg_q = sim.max(3)                       # for each query patch
        arg_c = sim.argmax(2)                            # for each candidate patch
        mutual = torch.gather(arg_c, 2, arg_q) == torch.arange(sim.shape[2])
        out[rows] = (best_q * mutual).sum(2).numpy()
        count[rows] = mutual.float().sum(2).numpy()
    return out, count


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default="@bf16")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.4, 0.8])
    args = parser.parse_args()
    cache = CACHE
    st = Study(PACK, CACHE)
    tag = args.tag
    train_local = np.load(cache / f"local__train{tag}.npy", mmap_mode="r")
    starter_local = np.load(cache / f"local__starter{tag}.npy", mmap_mode="r")
    n_train = len(train_local)

    class Both:  # [train ; starter] without concatenating on disk
        def __getitem__(self, rows):
            rows = np.asarray(rows)
            out = np.empty((len(rows),) + train_local.shape[1:], dtype=np.float16)
            a = rows < n_train
            out[a] = train_local[rows[a]]
            out[~a] = starter_local[rows[~a] - n_train]
            return out

    both = Both()
    rows_out, errs = [], {}
    tick = time.time()

    def run(name, split, query_rows):
        """Returns {(lambda, head): errors} for one protocol slice."""
        bank_rows = st.bank_rows(split)
        D = st.desc(name, "orig", C, tag)
        local_q = np.load(cache / f"local__{name}{tag}.npy", mmap_mode="r")
        if query_rows is not None:
            D = D[query_rows]
            local_q = local_q[query_rows]
        S = st.similarity(D, C, tag, split)
        top = np.argsort(-S, axis=1)[:, : args.k]
        score, count = match_scores(local_q, both, bank_rows[top])
        result = {}
        gps = st.gps[name] if query_rows is None else st.gps[name][query_rows]
        view = st.bank_view(split)
        for lam in args.lambdas:
            S2 = S.copy()
            np.put_along_axis(S2, top, np.take_along_axis(S, top, 1) + lam * score / 256.0, 1)
            for head_name, head in HEADS.items():
                if head is None:
                    xy = H.predict_krr(S2, st.coef([C], tag, split, 0.02, 1.0), view.xy, 0.02)
                else:
                    xy = st._head(S2, [C], tag, split, head)
                result[lam, head_name] = haversine_m(st.geo.to_gps(xy), gps)
        return result, float(count.mean())

    total = {}
    for name in ("2026", "2025", "starter"):
        res, matches = run(name, None, None)
        for key, err in res.items():
            total.setdefault(key, {})[name] = err
        print(f"{name}: mean mutual matches per pair {matches:.1f}  [{time.time() - tick:.0f}s]", flush=True)
    cv = {}
    for split, rows in enumerate(st.splits):
        res, _ = run("starter", split, rows)
        for key, err in res.items():
            cv.setdefault(key, np.zeros(len(st.starter_xy)))[rows] += err / (len(st.splits) // 4)
    for key, err in cv.items():
        total[key]["starter_cv"] = err
    for (lam, head), e in sorted(total.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        r = {"lambda": lam, "head": head, "k": args.k, **summarize(e)}
        rows_out.append(r)
        print(f"{head:6s} lambda {lam:4.2f}: 26 {r['2026_mean']:6.2f} 25 {r['2025_mean']:6.2f} comb {r['combined_mean']:6.2f} "
              f"o100 {r['combined_over100']:3d} p90 {r['combined_p90']:5.1f} st {r['starter_mean']:6.2f} stcv {r['starter_cv_mean']:5.2f}", flush=True)
    out = (RESULTS / "rerank"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(out / f"rerank{tag}_k{args.k}.csv", index=False)
    np.savez_compressed(out / f"rerank{tag}_k{args.k}_errors.npz",
                        **{f"{lam}|{head}|{p}": v.astype(np.float32) for (lam, head), d in total.items() for p, v in d.items()})


if __name__ == "__main__":
    main()
