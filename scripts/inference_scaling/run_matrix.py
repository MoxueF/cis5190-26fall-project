"""Score a named list of pipelines under all protocols and append to one CSV.

    python run_matrix.py <group> [more groups]
"""
import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from its_eval import Study, summarize
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

KRR = ("krr", {})
CL20 = ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0})
CL10 = ("cluster", {"k": 10, "tau": 0.05, "radius": 40.0})
F, T, C = "frozen", "triplet", "contrastive"
TTA_SETS = {"hflip": ["orig", "hflip"], "c90": ["orig", "center90"], "c80": ["orig", "center80"],
            "lr80": ["orig", "left80", "right80"], "c90+c80": ["orig", "center90", "center80"],
            "c80+lr80": ["orig", "center80", "left80", "right80"],
            "gamma": ["orig", "gamma080", "gamma125"], "yaw8": ["orig", "yaw-8", "yaw+8"],
            "tb80": ["orig", "top80", "bottom80"],
            "c80+lr80+tb80": ["orig", "center80", "left80", "right80", "top80", "bottom80"]}


def groups():
    g = {}
    ens = []
    for head_name, head in (("krr", KRR), ("cl20", CL20)):
        for models in ([F], [T], [C], [F, C], [T, C], [F, T], [F, T, C]):
            name = "+".join(m[:4] for m in models)
            ens.append((f"{name} | pred-mean | {head_name}", dict(models=models, views=["orig"], head=head)))
            if len(models) > 1:
                ens.append((f"{name} | sim-mean | {head_name}",
                            dict(models=models, views=["orig"], head=head, model_fusion="sim-mean")))
        ens.append((f"froz+trip+cont | pred-median | {head_name}",
                    dict(models=[F, T, C], views=["orig"], head=head, model_fusion="pred-median")))
    g["ensemble"] = ens
    for tag, label in (("@bf16", "bf16"), ("", "fp32")):
        tta = [(f"{label} orig | cont | krr", dict(models=[C], views=["orig"], tag=tag, head=KRR)),
               (f"{label} orig | cont | cl20", dict(models=[C], views=["orig"], tag=tag, head=CL20))]
        for key, views in TTA_SETS.items():
            for fusion in ("desc-mean", "sim-mean", "pred-mean"):
                tta.append((f"{label} {key} | cont | krr | {fusion}",
                            dict(models=[C], views=views, tag=tag, head=KRR, view_fusion=fusion)))
            tta.append((f"{label} {key} | cont | cl20 | desc-mean",
                        dict(models=[C], views=views, tag=tag, head=CL20, view_fusion="desc-mean")))
        g[f"tta_{label}"] = tta
    # Hold the final model and reference bank fixed while varying query views.
    g["tta_518"] = [
        (f"518 | {key} | hybrid", dict(models=[C], views=views, tag="@r518",
                                      head=("hybrid", {}), view_fusion="desc-mean"))
        for key, views in {"orig": ["orig"], **TTA_SETS}.items()
    ]
    res = []
    for tag in ("@bf16", "@r322@bf16", "@r448@bf16", "", "@r322"):
        for head_name, head in (("krr", KRR), ("cl20", CL20)):
            res.append((f"res{tag or '@fp32'} | cont | {head_name}", dict(models=[C], views=["orig"], tag=tag, head=head)))
            res.append((f"res{tag or '@fp32'} | froz+trip+cont sim-mean | {head_name}",
                        dict(models=[F, T, C], views=["orig"], tag=tag, head=head, model_fusion="sim-mean")))
    g["resolution"] = res
    return g


def main():
    st = Study(PACK, CACHE)
    out = (RESULTS / "matrix"); out.mkdir(parents=True, exist_ok=True)
    all_groups = groups()
    for group in sys.argv[1:]:
        rows, errs = [], {}
        tick = time.time()
        last_tag = None
        for label, pipe in all_groups[group]:
            if pipe.get("tag", "") != last_tag:  # one tag's arrays at a time keeps memory flat
                st._desc.clear(); st._gram.clear(); st._coef.clear()
                last_tag = pipe.get("tag", "")
            try:
                if group == "tta_518":
                    e = st.errors(pipe, protocols=("2026", "2025", "starter"))
                else:
                    e = st.errors(pipe)
            except FileNotFoundError as missing:
                print(f"skip {label}: {Path(str(missing.filename)).name}", flush=True)
                continue
            errs[label] = e
            rows.append({"group": group, "pipeline": label, "forwards": len(pipe["views"]),
                         "tails": len(pipe["models"]), **summarize(e)})
            r = rows[-1]
            cv = (f"stcv {r['starter_cv_mean']:5.2f} p90 {r['starter_cv_p90']:5.1f} "
                  if "starter_cv_mean" in r else "")
            print(f"{label:46s} 26 {r['2026_mean']:6.2f} 25 {r['2025_mean']:6.2f} comb {r['combined_mean']:6.2f} "
                  f"o100 {r['combined_over100']:3d} st {r['starter_mean']:6.2f} "
                  f"{cv}[{time.time() - tick:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(out / f"{group}.csv", index=False)
        np.savez_compressed(out / f"{group}_errors.npz",
                            **{f"{l}|{p}": v.astype(np.float32) for l, d in errs.items() for p, v in d.items()})


if __name__ == "__main__":
    main()
