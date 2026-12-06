"""Head variants under all four protocols (single model, original view)."""
import sys, json, time
import numpy as np, pandas as pd
from its_eval import Study, summarize
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401
model = sys.argv[1] if len(sys.argv) > 1 else "contrastive"
st = Study(PACK, CACHE)
heads = {"krr h.02 r1 (current)": ("krr", {}),
         "krr h.015 r1": ("krr", {"width": 0.015}), "krr h.01 r1": ("krr", {"width": 0.01}),
         "krr h.015 r.1": ("krr", {"width": 0.015, "ridge": 0.1}), "krr h.02 r.1": ("krr", {"ridge": 0.1}),
         "krr h.01 r.1": ("krr", {"width": 0.01, "ridge": 0.1}), "krr h.03 r1": ("krr", {"width": 0.03}),
         "topk k5 t.02": ("topk", {"k": 5, "tau": 0.02}), "topk k3 t.02": ("topk", {"k": 3, "tau": 0.02}),
         "topk k10 t.02": ("topk", {"k": 10, "tau": 0.02}), "topk k5 t.05": ("topk", {"k": 5, "tau": 0.05}),
         "top1": ("topk", {"k": 1, "tau": 0.02}),
         "cluster k10 r40 t.05": ("cluster", {"k": 10, "tau": 0.05, "radius": 40.0}),
         "cluster k20 r40 t.05": ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0}),
         "cluster k20 r40 t.02": ("cluster", {"k": 20, "tau": 0.02, "radius": 40.0}),
         "cluster k20 r25 t.02": ("cluster", {"k": 20, "tau": 0.02, "radius": 25.0}),
         "cluster k10 r15 t.02": ("cluster", {"k": 10, "tau": 0.02, "radius": 15.0}),
         "geomedian k10 t.02": ("geomedian", {"k": 10, "tau": 0.02})}
rows, errs = [], {}
t = time.time()
for label, head in heads.items():
    e = st.errors({"models": [model], "views": ["orig"], "head": head})
    errs[label] = e; rows.append({"head": label, **summarize(e)})
    print(f"{label:24s} 2026 {e['2026'].mean():6.2f} 2025 {e['2025'].mean():6.2f} starter {e['starter'].mean():6.2f} starter_cv {e['starter_cv'].mean():6.2f} (med {np.median(e['starter_cv']):.2f}, p90 {np.percentile(e['starter_cv'],90):.1f})  {time.time()-t:.0f}s", flush=True)
pd.DataFrame(rows).to_csv((RESULTS / f"phase2/heads_all_protocols_{model}.csv"), index=False)
np.savez_compressed((RESULTS / f"phase2/heads_all_protocols_{model}_errors.npz"), **{f"{h}|{p}": v.astype(np.float32) for h, d in errs.items() for p, v in d.items()})
