"""Render the markdown tables of the inference-time scaling report from result files.

    python make_report.py > tables.md

Narrative text lives in docs/inference-time-scaling-2026-12-05.md; every number
in its tables is produced here from the CSV / JSON files under results/.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from its_lib import RESULTS  # noqa: E402,F401

R = RESULTS
B = (RESULTS / "bench")


def md(frame, digits=2):
    frame = frame.copy()
    for col in frame.columns:
        if frame[col].dtype.kind == "f":
            whole = frame[col].dropna().apply(float.is_integer).all()
            frame[col] = frame[col].map(lambda v: "" if pd.isna(v) else (f"{int(v)}" if whole else f"{v:.{digits}f}"))
    frame.columns = [str(c).replace("|", "·") for c in frame.columns]
    for col in frame.columns:
        if frame[col].dtype == object:
            frame[col] = frame[col].map(lambda v: str(v).replace("|", "·"))
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "|".join("---" if frame[c].dtype == object and i == 0 else "---:" for i, c in enumerate(frame.columns)) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def section(title):
    print(f"\n### {title}\n")


# ---- Phase 1 ---------------------------------------------------------------
lat = json.loads((B / "fp32_resolution_latency.json").read_text())
prec = json.loads((B / "bench_precision.json").read_text())
section("T1 分辨率与单张延迟（FP32，2 vCPU，batch 16）")
rows = [{"编码边长": int(s), "patch 数": (int(s) // 14) ** 2, "ms/张": lat[s], "相对 224": lat[s] / lat["224"]} for s in ("224", "280", "322", "392", "448")]
print(md(pd.DataFrame(rows)))
section("T2 精度变体（224，2 线程，batch 8）")
v = prec["precision_threads2_batch8"]
rows = [{"变体": "FP32", "ms/张": v["fp32"]["ms_per_image"], "与 FP32 特征的平均余弦": 1.0},
        {"变体": "BF16 autocast", "ms/张": v["bf16_autocast"]["ms_per_image"], "与 FP32 特征的平均余弦": v["bf16_autocast"]["mean_cosine_to_fp32"]},
        {"变体": "INT8 动态量化", "ms/张": v["int8_dynamic_linear"]["ms_per_image"], "与 FP32 特征的平均余弦": v["int8_dynamic_linear"]["mean_cosine_to_fp32"]}]
print(md(pd.DataFrame(rows), 4))
section("T3 官方评测脚本端到端（候选提交，2 vCPU）")
rows = []
for n in (120, 600):
    e = json.loads((B / f"e2e/e2e_{n}_submission.json").read_text())
    rows.append({"测试行数": n, "进程总耗时 s": e["wall_s"], "total_infer_s": float(e["total_infer_s"]),
                 "avg_infer_ms": float(e["avg_infer_ms"]), "峰值内存 MB": e["peak_rss_mb"]})
print(md(pd.DataFrame(rows), 1))
section("T4 时间预算表：各测试集规模下可用的最高编码分辨率")
FIXED, DECODE = 5.0, 0.020
for label, factor in (("本机实测（2 vCPU）", 1.0), ("按排行榜实测速度校准（×0.63）", 0.63)):
    rows = []
    for n in (120, 250, 500, 1000, 1500, 2000):
        row = {"测试图片数": n}
        for budget in (60, 120, 180, 240, 300, 360, 420):
            best = "超时"
            for side in ("224", "322", "448"):
                if FIXED + n * factor * (DECODE + (lat[side] + lat["locate_ms_per_image"]) / 1e3) <= budget:
                    best = side
            passes = math.floor((budget - FIXED - n * factor * DECODE) / (n * factor * lat["224"] / 1e3))
            row[f"{budget} s"] = f"{best}（{max(passes, 0)}）"
        rows.append(row)
    print(f"**{label}**。格内为可用的最高分辨率，括号内为按 224 计的最大 forward 次数。\n")
    print(md(pd.DataFrame(rows)) + "\n")

# ---- final candidates --------------------------------------------------------
cand = pd.read_csv(R / "final/candidates.csv")
ci = json.loads((R / "final/candidates_paired_vs_baseline.json").read_text())
section("T5 候选方案对比（Contrastive SALAD，参考库仅含本组训练视角）")
def delta(k, name):
    d = ci[k].get(name)
    return "" if d is None else f"{d['mean_delta']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]"


rows = []
for _, c in cand.iterrows():
    k = c["candidate"]
    rows.append({"方案（编码边长 | 定位头）": k, "2026": c["2026_mean"], "2025": c["2025_mean"], "合并": c["combined_mean"],
                 "合并中位数": c["combined_median"], "合并 P90": c["combined_p90"], "合并 P95": c["combined_p95"],
                 "合并 >100 m": float(c["combined_over100"]), "起始集": c["starter_mean"],
                 "2026 Δ [95% CI]": delta(k, "2026"), "合并 Δ [95% CI]": delta(k, "combined"),
                 "起始集 Δ [95% CI]": delta(k, "starter")})
print(md(pd.DataFrame(rows)))
section("T6 推荐方案与当前提交的完整指标")
rows = []
for k in ("224 | KRR h=0.02 ridge=1", "322 | mean(cluster, top-5)", "448 | mean(cluster, top-5)"):
    c = cand[cand.candidate == k].iloc[0]
    for name, label in (("2026", "2026"), ("2025", "2025"), ("combined", "合并"), ("starter", "起始集")):
        if pd.isna(c[f"{name}_mean"]):
            continue
        rows.append({"方案": k, "数据集": label, "均值": c[f"{name}_mean"], "中位数": c[f"{name}_median"], "P90": c[f"{name}_p90"],
                     "P95": c[f"{name}_p95"], "≤5 m": f"{100 * c[f'{name}_acc5']:.1f}%", "≤10 m": f"{100 * c[f'{name}_acc10']:.1f}%",
                     "≤20 m": f"{100 * c[f'{name}_acc20']:.1f}%", "≤50 m": f"{100 * c[f'{name}_acc50']:.1f}%", ">100 m": float(c[f"{name}_over100"])})
print(md(pd.DataFrame(rows)))

# ---- Phase 2 ---------------------------------------------------------------
section("T7 定位头消融（Contrastive，224，各族最优与关键对照）")
t = pd.concat([pd.read_csv(R / "phase2/phase2_test.csv"), pd.read_csv(R / "phase2/phase2_cv.csv")])
t = t[t.model == "contrastive"]
piv = t.pivot_table(index=["family", "method"], columns="set", values="mean").reset_index()
o100 = t[t.set == "combined"].set_index("method")["over100"]
p90 = t[t.set == "combined"].set_index("method")["p90"]
keep = list(piv.sort_values("combined").groupby("family").head(1)["method"])
keep += ["krr_h0.02_r1.0", "krr_h0.005_r1.0", "krr_h0.01_r1.0", "krr_h0.03_r1.0", "krr_h0.05_r1.0", "top1", "topk_k5_t0.02",
         "cluster_k20_r40_t0.05", "mk_mean_h.005-.05_all", "mk_mean_h.01-.02-.03", "nw_h0.02", "localkrr_k100_h0.02",
         "geomedian_k10_t0.02", "krr_h0.015_r0.1", "krr_h0.02_r1.0_uniform"]
sel = piv[piv.method.isin(dict.fromkeys(keep))].sort_values("combined")
sel = sel.assign(o=sel.method.map(o100), p=sel.method.map(p90))[["family", "method", "2026", "2025", "combined", "p", "o", "starter", "cv"]]
sel.columns = ["族", "方法", "2026", "2025", "合并", "合并 P90", "合并 >100 m", "起始集", "训练照片 CV"]
print(md(sel))
print(f"\n共评测 {t.method.nunique()} 种定位头变体，完整结果见 `phase2/phase2_test.csv` 与 `phase2/phase2_cv.csv`。")
section("T8 训练照片交叉验证（5 折，按 5 m 位置聚类分组；Contrastive）")
frames = []
for tag, label in (("@bf16", "224"), ("@r322@bf16", "322")):
    f = pd.read_csv(R / f"phase2/cv_train_photos{tag}_contrastive.csv")[["head", "mean", "median", "p90", "p95"]]
    frames.append(f.rename(columns={"mean": f"{label} 均值", "median": f"{label} 中位数", "p90": f"{label} P90", "p95": f"{label} P95"}).set_index("head"))
print(md(pd.concat(frames, axis=1).reset_index().rename(columns={"head": "定位头"})))

# ---- Phase 3 ---------------------------------------------------------------
section("T9 TTA 消融（Contrastive，224，BF16 特征；基线为单视角）")
tta = pd.read_csv(R / "matrix/tta_bf16.csv")
show = tta[["pipeline", "forwards", "2026_mean", "2025_mean", "combined_mean", "combined_over100", "starter_mean"]].copy()
show.columns = ["视角组合 | 模型 | 定位头 | 融合层级", "forward 次数", "2026", "2025", "合并", "合并 >100 m", "起始集"]
show["合并 >100 m"] = show["合并 >100 m"].astype(float)
show["forward 次数"] = show["forward 次数"].astype(float)
print(md(show))
late = R / "matrix/tta_views_2026_starter.csv"
if late.exists():
    section("T10 其余 TTA 视角（仅 2026 与起始集；Δ 为相对单视角混合定位头的配对差）")
    f = pd.read_csv(late)[["views", "forwards", "fusion", "2026_hybrid", "2026_hybrid_delta", "2026_hybrid_ci", "starter_hybrid", "starter_hybrid_delta", "starter_hybrid_ci", "2026_krr_delta", "starter_krr_delta"]]
    f["forwards"] = f["forwards"].astype(float)
    f.columns = ["视角", "forward 次数", "融合", "2026", "2026 Δ", "2026 95% CI", "起始集", "起始集 Δ", "起始集 95% CI", "KRR 头 2026 Δ", "KRR 头 起始集 Δ"]
    print(md(f))

# ---- resolution --------------------------------------------------------------
trend = R / "matrix/resolution_trend_2026_starter.csv"
if trend.exists():
    section("T11 编码分辨率趋势（Contrastive，BF16 特征；448 未跑 2025）")
    f = pd.read_csv(trend)[["resolution", "head", "2026_mean", "2026_p90", "2026_over100", "starter_mean", "starter_p90"]]
    f["resolution"] = f["resolution"].astype(float); f["2026_over100"] = f["2026_over100"].astype(float)
    f.columns = ["编码边长", "定位头", "2026", "2026 P90", "2026 >100 m", "起始集", "起始集 P90"]
    print(md(f))
section("T12 224 与 322 融合、BF16 与 FP32 对照")
f = pd.concat([pd.read_csv(R / "matrix/resolution.csv"), pd.read_csv(R / "matrix/multires.csv")])
f = f[["pipeline", "2026_mean", "2025_mean", "combined_mean", "combined_over100", "starter_mean"]].drop_duplicates("pipeline")
f["combined_over100"] = f["combined_over100"].astype(float)
f.columns = ["配置", "2026", "2025", "合并", "合并 >100 m", "起始集"]
print(md(f))

# ---- Phase 4 ---------------------------------------------------------------
section("T13 模型集成（224，FP32；krr = 当前 KRR，cl20 = 聚类投票）")
f = pd.read_csv(R / "matrix/ensemble.csv")[["pipeline", "tails", "2026_mean", "2025_mean", "combined_mean", "combined_over100", "starter_mean"]]
f["tails"] = f["tails"].astype(float); f["combined_over100"] = f["combined_over100"].astype(float)
f.columns = ["模型 | 融合 | 定位头", "尾部数", "2026", "2025", "合并", "合并 >100 m", "起始集"]
print(md(f))
vs = json.loads((RESULTS / "bench/verify_shared.json").read_text())
print(f"\n共享骨干数值一致性（32 张图）：三个模型的描述子与独立模型逐位相同（最大绝对差 "
      f"{max(m['max_abs_descriptor_diff'] for m in vs['models'].values()):.1f}）；共享版三模型 {vs['shared_three_models_s'] / 32 * 1e3:.0f} ms/张，"
      f"三个独立模型 {vs['standalone_three_models_s'] / 32 * 1e3:.0f} ms/张。")

# ---- Phase 5 ---------------------------------------------------------------
section("T14 置信度信号与定位误差的关系（Contrastive，224，KRR 预测）")
sig = json.loads((R / "phase5/phase5_signals.json").read_text())["signals"]
names = {"top1": "Top-1 余弦", "margin": "Top-1 与 Top-2 间隔", "margin5": "Top-1 与 Top-5 间隔", "entropy": "Top-K 相似度熵",
         "spread_m": "Top-K GPS 空间离散度", "best_region_mass": "最大 25 m 区域的权重占比", "top1_top2_distance_m": "Top-1 与 Top-2 的地理距离",
         "krr_vs_topk_m": "KRR 与 top-5 预测差", "krr_vs_cluster_m": "KRR 与聚类投票预测差", "model_disagreement_m": "三模型预测分歧"}
rows = []
for key, label in names.items():
    row = {"信号": label}
    for s in ("2026", "2025", "starter"):
        row[f"{s} Spearman"] = sig[s][key]["spearman"]; row[f"{s} AUROC(>50 m)"] = sig[s][key]["auroc_err_gt_50m"]
    rows.append(row)
print(md(pd.DataFrame(rows), 3))
section("T15 只对最不确定的图片使用额外计算（信号：Top-K 空间离散度；阈值取自另一数据集）")
pol = pd.read_csv(R / "phase5/phase5_policies.csv")
f = pol[pol.signal == "spread_m"].pivot_table(index=["extra", "set"], columns="target_fraction", values="mean").reset_index()
basev = pol[pol.signal == "spread_m"].groupby(["extra", "set"])["base_mean"].first().reset_index()
f = f.merge(basev, on=["extra", "set"])
f = f[["extra", "set", "base_mean", 0.1, 0.2, 0.3, 0.5, 1.0]]
f.columns = ["额外计算", "数据集", "不使用", "最难 10%", "最难 20%", "最难 30%", "最难 50%", "全部"]
print(md(f))

# ---- Phase 6 / others ---------------------------------------------------------
section("T16 空间先验（仅由训练 GPS 构建）")
f = pd.read_csv(R / "phase6/phase6_priors.csv").pivot_table(index=["head", "prior"], columns="set", values="mean").reset_index()
f.columns = ["定位头", "先验", "2025", "2026", "起始集"]
print(md(f))
rep = json.loads((R / "phase6/phase6_report.json").read_text())
print("\n" + "；".join(f"{s}：真值落在训练点凸包外 {100 * rep[s]['truth_outside_train_hull']:.1f}%，KRR 预测距任何训练点超过 15 m 的占 "
                     f"{100 * rep[s]['krr']['pred_gt_15m_from_any_train']:.1f}%" + (f"（这些图平均误差 {rep[s]['krr']['mean_err_when_gt_15m']:.1f} m，其余 {rep[s]['krr']['mean_err_when_le_15m']:.1f} m）" if rep[s]['krr']['mean_err_when_gt_15m'] else "")
                     for s in ("2026", "2025", "starter")) + "。")
section("T17 局部特征重排序（top-40 候选，SALAD 128 维 patch 特征互近邻匹配）")
f = pd.read_csv(R / "rerank/rerank@bf16_k40.csv")[["head", "lambda", "2026_mean", "2025_mean", "combined_mean", "combined_over100", "starter_mean"]]
f["combined_over100"] = f["combined_over100"].astype(float)
f.columns = ["定位头", "λ", "2026", "2025", "合并", "合并 >100 m", "起始集"]
print(md(f))
section("T18 课程起始照片进入参考库（仅作分析，候选提交未采用）")
sb = json.loads((R / "starter_bank/starter_bank.json").read_text())
rows = []
for model in ("frozen", "triplet", "contrastive"):
    r = sb[model]
    rows.append({"模型": model, "起始集·不入库": r["bank_without_starter"]["mean"], "起始集·留出整点": r["leave_point_out"]["mean"],
                 "起始集·随机留出 12.5%": r["random_image_holdout_12.5pct"]["mean"], "起始集·随机留出 23%": r["random_image_holdout_23pct"]["mean"],
                 "2026·入库后": r["2026_with_starter_in_bank"]["mean"], "2026·基线": r["2026_baseline"]["mean"],
                 "2025·入库后": r["2025_with_starter_in_bank"]["mean"], "2025·基线": r["2025_baseline"]["mean"]})
print(md(pd.DataFrame(rows)))
print(f"\n起始集 {sb['starter_images']} 张，文件编号 {sb['file_number_range'][0]}–{sb['file_number_range'][1]}，区间内缺失 {sb['numbers_missing_in_range']} 个编号，"
      f"按五等分区间的缺失数为 {sb['missing_by_fifths_of_range']}。")
pp = R / "final/pareto_points.csv"
if pp.exists():
    section("T19 Pareto 图数据点（FP32 延迟，2 vCPU）")
    f = pd.read_csv(pp); f.columns = ["类别", "配置", "ms/张", "2026 均值", "起始集均值"]
    print(md(f))
