"""Phase 5: do cheap confidence signals predict localisation error, and does
spending extra computation on the least confident images pay off?

Signals come from the contrastive model's similarity matrix (one forward).
"extra" predictions are any more expensive pipelines; the script reports the
mean error when only the hardest fraction of images receives them.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import its_head as H
from its_eval import Study
from its_lib import haversine_m
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

KRR = ("krr", {}); CL20 = ("cluster", {"k": 20, "tau": 0.05, "radius": 40.0})
F, T, C = "frozen", "triplet", "contrastive"


def auroc(score, positive):
    order = np.argsort(score); rank = np.empty(len(score)); rank[order] = np.arange(1, len(score) + 1)
    n1 = positive.sum(); n0 = len(score) - n1
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main(extra_tag=""):
    st = Study(PACK, CACHE); out = (RESULTS / "phase5"); out.mkdir(parents=True, exist_ok=True)
    base_pipe = dict(models=[C], views=["orig"], head=KRR)
    extras = {"cluster head (free)": dict(models=[C], views=["orig"], head=CL20),
              "3-model ensemble, krr (+2 tails)": dict(models=[F, T, C], views=["orig"], head=KRR, model_fusion="sim-mean"),
              "3-model ensemble, cluster (+2 tails)": dict(models=[F, T, C], views=["orig"], head=CL20)}
    for label, views in (("TTA c80+lr80, cluster (+3 fwd)", ["orig", "center80", "left80", "right80"]),
                         ("TTA hflip, cluster (+1 fwd)", ["orig", "hflip"])):
        extras[label] = dict(models=[C], views=views, tag=extra_tag, head=CL20)
    report, rows = {"signals": {}, "policies": {}}, []
    sig_all, err_all, extra_all = {}, {}, {}
    for name in ("2026", "2025", "starter"):
        xy = {"krr": st.predict(base_pipe, name)}
        S = st.similarity(st.desc(name, "orig", C), C, "", None)
        view = st.bank_view(None)
        sig = H.confidence_signals(S, view)
        xy["topk"] = H.topk_softmax(S, view, 5, 0.02)
        xy["cluster"] = H.cluster_vote(S, view, 20, 0.05, 40.0)
        per_model = np.stack([st.predict(dict(models=[m], views=["orig"], head=KRR), name) for m in (F, T, C)])
        sig["krr_vs_topk_m"] = np.linalg.norm(xy["krr"] - xy["topk"], axis=1)
        sig["krr_vs_cluster_m"] = np.linalg.norm(xy["krr"] - xy["cluster"], axis=1)
        sig["model_disagreement_m"] = np.linalg.norm(per_model - per_model.mean(0), axis=2).max(0)
        err = haversine_m(st.geo.to_gps(xy["krr"]), st.gps[name])
        # orientation so that larger = less confident
        risk = {"top1": -sig["top1"], "margin": -sig["margin"], "margin5": -sig["margin5"],
                "entropy": sig["entropy"], "spread_m": sig["spread_m"],
                "best_region_mass": -sig["best_region_mass"],
                "top1_top2_distance_m": sig["top1_top2_distance_m"], "krr_vs_topk_m": sig["krr_vs_topk_m"],
                "krr_vs_cluster_m": sig["krr_vs_cluster_m"], "model_disagreement_m": sig["model_disagreement_m"]}
        report["signals"][name] = {k: {"spearman": float(spearmanr(v, err).statistic),
                                       "auroc_err_gt_25m": auroc(v, err > 25), "auroc_err_gt_50m": auroc(v, err > 50)}
                                   for k, v in risk.items()}
        sig_all[name], err_all[name] = risk, err
        extra_all[name] = {}
        for label, pipe in extras.items():
            try:
                extra_all[name][label] = haversine_m(st.geo.to_gps(st.predict(pipe, name)), st.gps[name])
            except FileNotFoundError:
                pass
    table = pd.DataFrame({(n, m): {k: v[m] for k, v in report["signals"][n].items()}
                          for n in report["signals"] for m in ("spearman", "auroc_err_gt_50m")})
    print(table.round(3).to_string())
    # policies: thresholds are absolute values of the signal chosen on a different set
    for signal in ("spread_m", "krr_vs_cluster_m", "best_region_mass", "entropy"):
        for label in extra_all["2026"]:
            for select, apply in (("2025", "2026"), ("2026", "2025"), ("2026", "starter")):
                for fraction in (0.1, 0.2, 0.3, 0.5, 1.0):
                    threshold = np.quantile(sig_all[select][signal], 1 - fraction) if fraction < 1 else -np.inf
                    hard = sig_all[apply][signal] >= threshold
                    mixed = np.where(hard, extra_all[apply][label], err_all[apply])
                    rows.append({"signal": signal, "extra": label, "threshold_from": select, "set": apply,
                                 "target_fraction": fraction, "actual_fraction": float(hard.mean()),
                                 "mean": float(mixed.mean()), "base_mean": float(err_all[apply].mean()),
                                 "all_extra_mean": float(extra_all[apply][label].mean()),
                                 "over100": int((mixed > 100).sum()), "p90": float(np.percentile(mixed, 90))})
    frame = pd.DataFrame(rows); frame.to_csv(out / f"phase5_policies{extra_tag}.csv", index=False)
    (out / f"phase5_signals{extra_tag}.json").write_text(json.dumps(report, indent=1))
    show = frame[(frame.signal == "spread_m")].pivot_table(index=["extra", "set"], columns="target_fraction", values="mean")
    print(show.round(2).to_string())
    show = frame[(frame.extra == "cluster head (free)")].pivot_table(index=["signal", "set"], columns="target_fraction", values="mean")
    print(show.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
