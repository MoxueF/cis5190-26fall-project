"""Resolution scaling details: head variants at 322 px and 224+322 fusion (contrastive)."""
import numpy as np, pandas as pd, time
from pathlib import Path
import its_head as H
from its_eval import Study, summarize
from its_lib import fit_krr, predict_krr, haversine_m
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401
C = "contrastive"; st = Study(PACK, CACHE)
A, B = "@bf16", "@r322@bf16"
heads = {"krr": ("krr", {}), "krr h.015 r.1": ("krr", {"width": 0.015, "ridge": 0.1}),
         "cl20": ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0}),
         "cl10": ("cluster", {"k": 10, "tau": 0.05, "radius": 40.0}), "topk5": ("topk", {"k": 5, "tau": 0.02})}
rows = []; errs = {}
def show(label, e):
    r = {"pipeline": label, **summarize(e)}; rows.append(r); errs[label] = e
    print(f"{label:34s} 26 {r['2026_mean']:6.2f} 25 {r['2025_mean']:6.2f} comb {r['combined_mean']:6.2f} o100 {r['combined_over100']:3d} p90 {r['combined_p90']:5.1f} p95 {r['combined_p95']:5.1f} st {r['starter_mean']:6.2f} stcv {r['starter_cv_mean']:5.2f}", flush=True)
for tag, name in ((A, "224"), (B, "322")):
    for h, head in heads.items():
        if tag == A and h in ("krr", "cl20"): continue
        show(f"{name} | {h}", st.errors(dict(models=[C], views=["orig"], tag=tag, head=head)))
# fusion of both resolutions at similarity level
def fused(name, split, rows_q):
    out = {}
    S = []
    for tag in (A, B):
        D = st.desc(name, "orig", C, tag); D = D if rows_q is None else D[rows_q]
        S.append(st.similarity(D, C, tag, split))
    S = np.mean(S, axis=0); view = st.bank_view(split); br = st.bank_rows(split)
    gram = np.mean([st.gram(C, tag)[np.ix_(br, br)] for tag in (A, B)], axis=0)
    coef = fit_krr(gram, view.xy, view.weights, 0.02, 1.0)
    out["224+322 sim-mean | krr"] = predict_krr(S, coef, view.xy, 0.02)
    out["224+322 sim-mean | cl20"] = H.cluster_vote(S, view, 20, 0.05, 40.0)
    return out
tot = {}
for name in ("2026", "2025", "starter"):
    for k, xy in fused(name, None, None).items():
        tot.setdefault(k, {})[name] = haversine_m(st.geo.to_gps(xy), st.gps[name])
cv = {}
for split, rq in enumerate(st.splits):
    for k, xy in fused("starter", split, rq).items():
        cv.setdefault(k, np.zeros(len(st.starter_xy)))[rq] += haversine_m(st.geo.to_gps(xy), st.gps["starter"][rq]) / (len(st.splits) // 4)
for k in tot:
    tot[k]["starter_cv"] = cv[k]; show(k, tot[k])
out = (RESULTS / "matrix"); pd.DataFrame(rows).to_csv(out / "multires.csv", index=False)
np.savez_compressed(out / "multires_errors.npz", **{f"{l}|{p}": v.astype(np.float32) for l, d in errs.items() for p, v in d.items()})
