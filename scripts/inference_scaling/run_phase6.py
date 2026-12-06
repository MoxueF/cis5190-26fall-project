"""Phase 6: spatial priors built from the training GPS labels only.

The course PDF does not mention external map data, so no walkway map is used.
Tests: (a) how often predictions leave the area covered by training photos,
(b) clamping to the training bounding box / convex hull, (c) pulling
predictions that are far from every training location toward the nearest one,
(d) a training-density prior inside the cluster vote.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import ConvexHull, Delaunay, cKDTree
import its_head as H
from its_eval import Study
from its_lib import haversine_m, metrics
from its_lib import CACHE, PACK, RESULTS  # noqa: E402,F401

C = "contrastive"
st = Study(PACK, CACHE); view = st.bank_view(None)
src = view.source_xy; tree = cKDTree(src); hull = Delaunay(src[ConvexHull(src).vertices])
lo, hi = src.min(0), src.max(0)
density = np.array([len(n) for n in tree.query_ball_point(src, 20.0)], dtype=float)
rows, report = [], {}
for name in ("2026", "2025", "starter"):
    S = st.similarity(st.desc(name, "orig", C), C, "", None); gps = st.gps[name]
    base = {"krr": st.predict(dict(models=[C], views=["orig"], head=("krr", {})), name),
            "cluster": H.cluster_vote(S, view, 20, 0.05, 40.0)}
    truth_xy = st.geo.to_xy(gps)
    report[name] = {"truth_outside_train_hull": float((hull.find_simplex(truth_xy) < 0).mean()),
                    "truth_to_nearest_train_m_p95": float(np.percentile(tree.query(truth_xy)[0], 95))}
    for head, xy in base.items():
        err = haversine_m(st.geo.to_gps(xy), gps); dist, near = tree.query(xy)
        outside = hull.find_simplex(xy) < 0
        report[name][head] = {"pred_outside_hull": float(outside.mean()),
                              "mean_err_outside_hull": float(err[outside].mean()) if outside.any() else None,
                              "pred_gt_15m_from_any_train": float((dist > 15).mean()),
                              "mean_err_when_gt_15m": float(err[dist > 15].mean()) if (dist > 15).any() else None,
                              "mean_err_when_le_15m": float(err[dist <= 15].mean())}
        variants = {"none": xy, "clamp to bbox": np.clip(xy, lo, hi)}
        for limit in (10.0, 15.0, 25.0):
            for alpha in (0.5, 1.0):
                pull = np.where((dist > limit)[:, None], xy + alpha * (src[near] - xy), xy)
                variants[f"pull toward nearest train if >{limit:.0f} m (alpha {alpha})"] = pull
        for label, v in variants.items():
            rows.append({"set": name, "head": head, "prior": label, **metrics(haversine_m(st.geo.to_gps(v), gps))})
    # density prior inside the cluster vote
    top, cand = H.candidates(S, view, 20, True)
    idx = np.argsort(-H.source_scores(S, view), axis=1)[:, :20]
    for beta in (0.25, 0.5, 1.0):
        w = np.exp((top - top[:, :1]) / 0.05) * density[idx] ** beta
        dmat = np.linalg.norm(cand[:, :, None] - cand[:, None], axis=3) <= 40.0
        best = (dmat * w[:, None, :]).sum(2).argmax(1); member = dmat[np.arange(len(S)), best]
        ww = w * member; xy = (ww[:, :, None] * cand).sum(1) / ww.sum(1, keepdims=True)
        rows.append({"set": name, "head": "cluster", "prior": f"training density^{beta} in vote",
                     **metrics(haversine_m(st.geo.to_gps(xy), gps))})
frame = pd.DataFrame(rows); out = (RESULTS / "phase6"); out.mkdir(parents=True, exist_ok=True)
frame.to_csv(out / "phase6_priors.csv", index=False); (out / "phase6_report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=None)[:1500])
print(frame.pivot_table(index=["head", "prior"], columns="set", values="mean").round(2).to_string())
print(frame.pivot_table(index=["head", "prior"], columns="set", values="over100").to_string())
