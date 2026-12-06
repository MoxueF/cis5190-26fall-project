"""Late experiments scored on 2026 + starter only: 448 px encoding and the
photometric / perspective / vertical-crop TTA views."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from its_eval import Study
from its_lib import haversine_m, metrics, paired
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

C = "contrastive"; st = Study(PACK, CACHE); SETS = ("2026", "starter")
KRR = ("krr", {}); TOP5 = ("topk", {"k": 5, "tau": 0.02}); CL20 = ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0})
def xy(tag, head, name, views=("orig",), fusion="desc-mean"):
    return st.predict(dict(models=[C], views=list(views), tag=tag, head=head, view_fusion=fusion), name)
def err(v, name): return haversine_m(st.geo.to_gps(v), st.gps[name])
rows = []; out = (RESULTS / "matrix")
if "res" in sys.argv:
    for res, tag in (("224", "@bf16"), ("322", "@r322@bf16"), ("448", "@r448@bf16")):
        e = {}
        for name in SETS:
            a, b, k = xy(tag, CL20, name), xy(tag, TOP5, name), xy(tag, KRR, name)
            e["KRR h=0.02 ridge=1", name] = err(k, name); e["top-5 softmax", name] = err(b, name)
            e["cluster vote", name] = err(a, name); e["mean(cluster, top-5)", name] = err((a + b) / 2, name)
        for head in ("KRR h=0.02 ridge=1", "top-5 softmax", "cluster vote", "mean(cluster, top-5)"):
            r = {"resolution": res, "head": head}
            for name in SETS:
                m = metrics(e[head, name]); r.update({f"{name}_{q}": m[q] for q in ("mean", "median", "p90", "p95", "over100")})
            rows.append(r)
    f = pd.DataFrame(rows); f.to_csv(out / "resolution_trend_2026_starter.csv", index=False)
    print(f[["resolution", "head", "2026_mean", "2026_p90", "2026_over100", "starter_mean", "starter_p90"]].round(2).to_string(index=False))
if "views" in sys.argv:
    tag = "@bf16"; base = {n: err((xy(tag, CL20, n) + xy(tag, TOP5, n)) / 2, n) for n in SETS}; basek = {n: err(xy(tag, KRR, n), n) for n in SETS}
    sets = {"top80+bottom80": ("orig", "top80", "bottom80"), "gamma 0.8/1.25": ("orig", "gamma080", "gamma125"),
            "yaw -8/+8 deg": ("orig", "yaw-8", "yaw+8"), "hflip": ("orig", "hflip"), "center80": ("orig", "center80"),
            "left80+right80": ("orig", "left80", "right80")}
    for label, views in sets.items():
        for fusion in ("desc-mean", "pred-mean"):
            r = {"views": label, "forwards": len(views), "fusion": fusion}
            for n in SETS:
                h = err((xy(tag, CL20, n, views, fusion) + xy(tag, TOP5, n, views, fusion)) / 2, n); k = err(xy(tag, KRR, n, views, fusion), n)
                r[f"{n}_hybrid"] = h.mean(); r[f"{n}_hybrid_delta"] = paired(h, base[n])["mean_delta"]; r[f"{n}_hybrid_ci"] = str(np.round(paired(h, base[n])["ci95"], 2).tolist())
                r[f"{n}_krr"] = k.mean(); r[f"{n}_krr_delta"] = (k - basek[n]).mean()
            rows.append(r)
    f = pd.DataFrame(rows); f.to_csv(out / "tta_views_2026_starter.csv", index=False)
    print("baseline hybrid", {n: round(base[n].mean(), 2) for n in SETS}, "krr", {n: round(basek[n].mean(), 2) for n in SETS})
    print(f.round(2).to_string(index=False))
