"""Accuracy-latency Pareto figure from the result tables (FP32 latency on 2 vCPUs)."""
import json
from pathlib import Path
import matplotlib
from its_lib import RESULTS  # noqa: E402,F401
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = RESULTS; lat = json.loads((RESULTS / "bench/fp32_resolution_latency.json").read_text())
HEAD_MS = lat["locate_ms_per_image"]; L224, L322, L448 = lat["224"] + HEAD_MS, lat["322"] + HEAD_MS, lat["448"] + HEAD_MS
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
cand = pd.read_csv(R / "final/candidates.csv").set_index("candidate")
ens = pd.read_csv(R / "matrix/ensemble.csv").set_index("pipeline")
tta = pd.read_csv(R / "matrix/tta_bf16.csv").set_index("pipeline")
points = []  # (group, label, ms, 2026, starter)
for name, label in (("224 | KRR h=0.02 ridge=1", "current submission"), ("224 | KRR h=0.015 ridge=0.1", "KRR h=0.015"),
                    ("224 | top-5 softmax", "top-5"), ("224 | cluster vote", "cluster vote"),
                    ("224 | mean(cluster, top-5)", "224 + hybrid head")):
    points.append(("One pass at 224 px", label, L224, cand.loc[name, "2026_mean"], cand.loc[name, "starter_mean"]))
e = ens.loc["froz+trip+cont | sim-mean | krr"]
points.append(("Extra passes at 224 px (KRR head)", "3-model ensemble", L224 + 2 * (208.5 - 177.4) / 2 * 1.0 + 0, e["2026_mean"], e["starter_mean"]))
for key, label, n in (("bf16 hflip | cont | krr | desc-mean", "TTA: h-flip", 2), ("bf16 c80 | cont | krr | desc-mean", "TTA: centre crop", 2),
                      ("bf16 lr80 | cont | krr | desc-mean", "TTA: left+right", 3), ("bf16 c80+lr80 | cont | krr | desc-mean", "TTA: 4 views", 4)):
    points.append(("Extra passes at 224 px (KRR head)", label, lat["224"] * n + HEAD_MS, tta.loc[key, "2026_mean"], tta.loc[key, "starter_mean"]))
points.append(("One pass at higher resolution", "322 px, KRR", L322, cand.loc["322 | KRR h=0.02 ridge=1", "2026_mean"], cand.loc["322 | KRR h=0.02 ridge=1", "starter_mean"]))
points.append(("One pass at higher resolution", "322 px + hybrid head", L322, cand.loc["322 | mean(cluster, top-5)", "2026_mean"], cand.loc["322 | mean(cluster, top-5)", "starter_mean"]))
trend = R / "matrix/resolution_trend_2026_starter.csv"
if trend.exists():
    t = pd.read_csv(trend); r = t[(t.resolution == 448) & (t["head"] == "mean(cluster, top-5)")]
    if len(r):
        points.append(("One pass at higher resolution", "448 px + hybrid head", L448, float(r["2026_mean"].iloc[0]), float(r["starter_mean"].iloc[0])))
frame = pd.DataFrame(points, columns=["group", "label", "ms", "e2026", "estarter"])
frame.to_csv(R / "final/pareto_points.csv", index=False)
colors = {"One pass at 224 px": BLUE, "Extra passes at 224 px (KRR head)": ORANGE, "One pass at higher resolution": AQUA}
markers = {"One pass at 224 px": "o", "Extra passes at 224 px (KRR head)": "s", "One pass at higher resolution": "D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True)
for ax, col, title in ((axes[0], "e2026", "2026 external set (1,140 photos)"), (axes[1], "estarter", "Course starter set (399 photos)")):
    best, front = float("inf"), []
    for _, p in frame.sort_values(["ms", col]).iterrows():
        if p[col] < best - 1e-9:
            best = p[col]; front.append(p)
    ax.step([p["ms"] for p in front] + [frame.ms.max() * 1.05], [p[col] for p in front] + [front[-1][col]],
            where="post", color=MUTED, lw=1.2, zorder=1, label="Pareto frontier")
    for group, g in frame.groupby("group", sort=False):
        ax.scatter(g.ms, g[col], s=70, c=colors[group], marker=markers[group], edgecolors="white", linewidths=2, zorder=3, label=group)
    names = {p["label"] for p in front} | {"current submission"}
    for _, p in frame.iterrows():
        if p["label"] in names:
            ax.annotate(f'{p["label"]}  {p[col]:.1f} m', (p["ms"], p[col]), xytext=(9, 3 if p["label"] != "current submission" else -4),
                        textcoords="offset points", fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("CPU time per image, ms (FP32, 2 vCPUs)", color=MUTED)
    ax.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    for side in ("left", "bottom"): ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED); ax.set_xlim(100, frame.ms.max() * 1.6)
    ax.set_ylabel("Mean Haversine error, m", color=MUTED)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("Accuracy vs. CPU latency, contrastive SALAD: resolution pays, extra views and ensembles do not", x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.95))
fig.savefig(R / "final/pareto_accuracy_latency.png", dpi=160)
print(frame.round(2).to_string(index=False))
