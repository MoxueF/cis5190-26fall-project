"""Train-photo cross-validation (5 folds of 5 m location groups) for a descriptor tag.

    python run_cv_tag.py @r322@bf16 [model]

Held-out photos are predicted from the remaining references.  The encoder was
fine-tuned with these photos, so absolute numbers are optimistic; the ranking
of heads is what this is used for.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
import its_head as H
from its_lib import Pack, haversine_m, metrics
from run_phase2 import photo_folds
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

tag = sys.argv[1] if len(sys.argv) > 1 else ""
model = sys.argv[2] if len(sys.argv) > 2 else "contrastive"
pack = Pack(PACK); table = pack.train_table()
feats = (pack.weights(model)["head"]["reference_features"].numpy() if tag == ""
         else np.load((CACHE / f"desc/train__orig{tag}__{model}.npy")))
bank = H.Bank(feats, table["gps"], table["source"]); bank.gram()
heads = {"krr h.02 r1": lambda S, b: H.krr(S, b), "krr h.015 r.1": lambda S, b: H.krr(S, b, 0.015, 0.1),
         "cl20 r40 t.05": lambda S, b: H.cluster_vote(S, b, 20, 0.05, 40.0),
         "cl10 r40 t.05": lambda S, b: H.cluster_vote(S, b, 10, 0.05, 40.0),
         "topk5 t.02": lambda S, b: H.topk_softmax(S, b, 5, 0.02), "topk5 t.05": lambda S, b: H.topk_softmax(S, b, 5, 0.05),
         "topk10 t.05": lambda S, b: H.topk_softmax(S, b, 10, 0.05)}
folds, _ = photo_folds(table); pred = {k: [] for k in heads}; truth = []
for held in folds:
    keep = np.setdiff1d(np.arange(len(table["source"])), held); db = bank.subset(keep)
    S = bank.gram()[np.ix_(held, keep)]
    for k, fn in heads.items(): pred[k].append(fn(S, db))
    truth.append(table["gps"][held])
truth = np.concatenate(truth); xy = {k: np.concatenate(v) for k, v in pred.items()}
xy["mean(cl20, topk5 t.02)"] = (xy["cl20 r40 t.05"] + xy["topk5 t.02"]) / 2
xy["mean(cl20, krr h.015 r.1)"] = (xy["cl20 r40 t.05"] + xy["krr h.015 r.1"]) / 2
rows = [{"tag": tag or "@fp32", "model": model, "head": k, **metrics(haversine_m(bank.geo.to_gps(v), truth))} for k, v in xy.items()]
frame = pd.DataFrame(rows); (RESULTS / "phase2").mkdir(exist_ok=True, parents=True)
frame.to_csv((RESULTS / f"phase2/cv_train_photos{tag}_{model}.csv"), index=False)
print(frame[["head", "mean", "median", "p90", "p95", "acc10", "over100"]].round(2).to_string(index=False))
