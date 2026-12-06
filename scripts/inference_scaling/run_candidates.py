"""Final candidate comparison (contrastive encoder), with paired bootstrap intervals.

Protocols: 2026, 2025, starter (reference bank = the team's training views only).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from its_eval import Study
from its_lib import haversine_m, metrics, paired
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

C = "contrastive"; st = Study(PACK, CACHE)
KRR = ("krr", {}); KRR2 = ("krr", {"width": 0.015, "ridge": 0.1})
TOP5 = ("topk", {"k": 5, "tau": 0.02}); CL20 = ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0})
SETS = ("2026", "2025", "starter")
def xy(tag, head, name): return st.predict(dict(models=[C], views=["orig"], tag=tag, head=head), name)
cands = {}
for res, tag in (("224", "@bf16"), ("322", "@r322@bf16"), ("448", "@r448@bf16")):
    sets = SETS if res != "448" else ("2026", "starter")  # 448 was not run on the 2025 set
    for label, head in (("KRR h=0.02 ridge=1", KRR), ("KRR h=0.015 ridge=0.1", KRR2), ("top-5 softmax", TOP5), ("cluster vote", CL20)):
        cands[f"{res} | {label}"] = {n: xy(tag, head, n) for n in sets}
    cands[f"{res} | mean(cluster, KRR h=0.015)"] = {n: (cands[f"{res} | cluster vote"][n] + cands[f"{res} | KRR h=0.015 ridge=0.1"][n]) / 2 for n in sets}
    cands[f"{res} | mean(cluster, top-5)"] = {n: (cands[f"{res} | cluster vote"][n] + cands[f"{res} | top-5 softmax"][n]) / 2 for n in sets}
errs = {k: {n: haversine_m(st.geo.to_gps(x), st.gps[n]) for n, x in v.items()} for k, v in cands.items()}
base = errs["224 | KRR h=0.02 ridge=1"]; rows = []; report = {}
for k, e in errs.items():
    row = {"candidate": k}; parts = list(e.items()); report[k] = {n: paired(e[n], base[n]) for n in e}
    if "2025" in e:
        both = np.concatenate([e["2026"], e["2025"]]); bb = np.concatenate([base["2026"], base["2025"]])
        parts.append(("combined", both)); report[k]["combined"] = paired(both, bb)
    for n, v in parts:
        m = metrics(v); row.update({f"{n}_{a}": m[a] for a in ("mean", "median", "p90", "p95", "acc5", "acc10", "acc20", "acc50", "over100")})
    rows.append(row)
frame = pd.DataFrame(rows); out = (RESULTS / "final"); out.mkdir(parents=True, exist_ok=True)
frame.to_csv(out / "candidates.csv", index=False); (out / "candidates_paired_vs_baseline.json").write_text(json.dumps(report, indent=1))
np.savez_compressed(out / "candidates_errors.npz", **{f"{k}|{n}": v.astype(np.float32) for k, d in errs.items() for n, v in d.items()})
np.savez_compressed(out / "candidates_predictions.npz", **{f"{k}|{n}": st.geo.to_gps(v) for k, d in cands.items() for n, v in d.items()})
show = frame[["candidate", "2026_mean", "2025_mean", "combined_mean", "combined_median", "combined_p90", "combined_p95", "combined_over100", "starter_mean", "starter_p90", "starter_over100"]]
print(show.round(2).to_string(index=False))
for k in report:
    c = report[k].get("combined"); s = report[k]["starter"]; a = report[k]["2026"]
    comb = f"combined {c['mean_delta']:+.2f} [{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]" if c else "combined n/a"
    print(f"{k:36s} {comb}  2026 {a['mean_delta']:+.2f} [{a['ci95'][0]:+.2f},{a['ci95'][1]:+.2f}]  starter {s['mean_delta']:+.2f} [{s['ci95'][0]:+.2f},{s['ci95'][1]:+.2f}]")
