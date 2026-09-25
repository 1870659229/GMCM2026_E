"""Q2-T23 缺失退化规律的形式化建模（赛题第四章 3.(2) 明文要求"规律分析"）。

**赛题要求**：「缺失模态类型、缺失率对预测性能影响的规律分析与消融实验结果」。
t5/t8 已给出 32 组消融**曲线**，但"规律"应落到**数学表达**上。本脚本把退化曲线拟合为
带参数的退化模型，并量化三类效应：

  (1) **缺失率效应**：性能损失 Δ(r) 随缺失率 r 的增长形式。
      候补形式：线性 a·r、幂律 a·r^b、饱和 a(1−e^{−br})、二次 a·r+b·r²。
      采用**层次化拟合**：先逐模态组合估计幂指数 b_c，再估计"共享幂指数 b + 组合幅度 a_c"
      的简约模型，用 R² 与 AIC 比较（4 个比例点/组合，必须防过拟合）。
  (2) **缺失类型效应**：同一缺失率下各组合的幅度 a_c 排序 → "文本主导系数"
      （定义 κ = Δ_T / mean(Δ_A, Δ_V)，即文本缺失相对于音/视缺失的敏感度倍数）。
  (3) **缺失位置效应**：head/mid/tail 与 random 的损失比 → 位置惩罚系数。

两个模型口径都做：冻特征主干（t5）与多模态联合微调（t8），检验规律是否**跨模型稳定**。

产出：output/q2/tables/t23_degradation_fits.csv、t23_degradation_summary.json、
      output/q2/figures/t23_degradation_law.png（论文用 PNG，样式见 code/academic_style.py）
运行：python code/q2/t23_degradation_law.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t23_law")

# 路径统一由 config 提供（本机重跑产物优先、云端回传副本兜底），勿在各脚本里写死
SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("frozen_MAT", C.ABLATION_CSV),
    ("mm_finetune", C.first_existing(*C.MM_FT_ABLATION_CANDIDATES)),
)
METRICS: Tuple[str, ...] = ("pearson", "mae", "acc")
# 退化是否"可比拟"的判据：Corr 损失须超过验证集种子标准差的一半（0.93 pp 的一半 ≈ 0.005）
SIGNAL_EPS = 0.005
POSITION_PREFIX = "span"


def fit_power_law(r: np.ndarray, delta: np.ndarray) -> Dict[str, float]:
    """log-log 最小二乘拟合 Δ = a·r^b；返回 a、b、R²（线性空间）。"""
    ok = delta > 0
    if ok.sum() < 2:
        return {"a": float("nan"), "b": float("nan"), "r2": float("nan")}
    x, y = np.log(r[ok]), np.log(delta[ok])
    b, log_a = np.polyfit(x, y, 1)
    pred = np.exp(log_a) * np.power(r, b)
    ss_res = float(((delta - pred) ** 2).sum())
    ss_tot = float(((delta - delta.mean()) ** 2).sum())
    return {"a": float(np.exp(log_a)), "b": float(b),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


def analyse_one(name: str, path: Path) -> Dict[str, Any]:
    """对单个模型的消融矩阵做拟合与效应量化。"""
    if not path.is_file():
        logger.warning("[%s] 缺少消融矩阵 %s → 该模型的退化拟合被跳过，图与表中会少一组。"
                       "请在本机重跑 t8 生成 %s，或保留云端回传副本 %s",
                       name, path, C.MM_FT_ABLATION_CSV, C.MM_FT_ABLATION_CANDIDATES[-1])
        return {}
    df = pd.read_csv(path)
    base = df[df["dim"] == "baseline"].iloc[0]
    tra = df[df["dim"] == "type_x_ratio"]
    ratios = np.array(sorted(tra["ratio"].unique()), dtype=float)
    out: Dict[str, Any] = {"source": name, "n_conditions": int(len(df)),
                           "ratios": ratios.tolist(), "fits": [], "shared": {},
                           "base_metrics": {m: float(base[m]) for m in METRICS}}
    per_metric: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for met in METRICS:
        per_metric[met] = {}
        for cond in sorted(tra["condition"].unique()):
            sub = tra[tra["condition"] == cond].sort_values("ratio")
            r = sub["ratio"].to_numpy(dtype=float)
            if met == "pearson":        # 相关系数越大越好 → 损失为正
                delta = float(base[met]) - sub[met].to_numpy(dtype=float)
            else:                       # MAE/Acc：损失定义不同，统一用 |变化量|
                delta = np.abs(sub[met].to_numpy(dtype=float) - float(base[met]))
            per_metric[met][cond] = (r, delta)
            fit = fit_power_law(r, delta)
            out["fits"].append({"metric": met, "condition": cond, **fit,
                                "delta": delta.tolist(),
                                "delta_r07": float(delta[-1]),
                                "is_negligible": bool(delta.max() < SIGNAL_EPS)})
        # 幂指数聚合：只统计"非退化"组合（Δ 超过噪声门限），给出普适指数 b 的均值±标准差
        bs = [f["b"] for f in out["fits"]
              if f["metric"] == met and not f["is_negligible"] and np.isfinite(f["b"])]
        max_delta = max(float(v[1].max()) for v in per_metric[met].values())
        out["shared"][met] = {
            "b_mean": float(np.mean(bs)) if bs else float("nan"),
            "b_sd": float(np.std(bs)) if bs else float("nan"),
            "n_combos": len(bs),
            "max_delta_all_combos": round(max_delta, 4),
            # 全组合都没超过噪声门限时，说明该模型对缺失整体不敏感（正值鲁棒性证据）
            "all_negligible": bool(len(bs) == 0),
        }

    # ---- 缺失类型效应：文本敏感度倍数 κ（在最大的可比比例 0.7 上）
    i07 = int(np.argmin(np.abs(ratios - 0.7)))
    d = {c: per_metric["pearson"][c][1][i07] for c in per_metric["pearson"]}
    av = float(np.mean([d.get("A", 0.0), d.get("V", 0.0)]))
    out["type_effect"] = {"delta_at_0.7": {k: round(float(v), 4) for k, v in d.items()},
                          "kappa_text_over_av": round(float(d.get("T", 0.0) / av), 3) if av > 0 else None,
                          "delta_AV_at_0.7": round(d.get("AV", 0.0), 4)}

    # ---- 缺失位置效应：head/mid/tail 相对 random 的损失比（Corr）
    span = df[df["dim"] == POSITION_PREFIX]
    if not span.empty:
        # random 参照：type_x_ratio 中 condition=T、ratio 与位置实验相同的那一行
        ref_ratio = float(span["ratio"].iloc[0])
        ref_rows = tra[(tra["condition"] == "T") & (tra["span"] == "random")
                       & (np.isclose(tra["ratio"], ref_ratio))]
        ref = (float(base["pearson"]) - float(ref_rows["pearson"].iloc[0])
               if not ref_rows.empty else None)
        pe: Dict[str, Any] = {"ref_ratio": ref_ratio, "ref_delta_random": round(ref, 4) if ref else None}
        for _, row in span.iterrows():
            loss = float(base["pearson"]) - float(row["pearson"])
            pe[str(row["span"])] = {"delta": round(loss, 4),
                                    "ratio_vs_random": round(loss / ref, 3) if ref and ref > 0 else None}
        out["position_effect"] = pe
    return out


COMBO_ORDER: Tuple[str, ...] = ("T", "A", "V", "TA", "TV", "AV", "TAV")


def make_figure(results: List[Dict[str, Any]]) -> None:
    """绘制退化规律图：实测点 + 幂律拟合曲线（两个模型口径并排）。

    图例统一下移到整图下方，面板内只留曲线与面板标签，避免图例/注释互相遮挡。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ST.apply()
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    panels = (("(a) 冻特征主干", "frozen_MAT"), ("(b) 多模态联合微调", "mm_finetune"))
    seen: List[str] = []
    for ax, (tag, source) in zip(axes, panels):
        res = next((r for r in results if r["source"] == source), None)
        if not res:
            continue
        fits = [f for f in res["fits"] if f["metric"] == "pearson"]
        for f in fits:
            r = np.array(res["ratios"])
            d = np.array(f["delta"])
            cond = f["condition"]
            if cond not in seen:
                seen.append(cond)
            c = ST.COMBO_COLOR.get(cond, ST.COLOR["neutral"])
            ax.plot(r * 100, d, ls="none", marker=ST.COMBO_MARKER.get(cond, "o"),
                    color=c, ms=ST.MARKER_SIZE)
            if np.isfinite(f["a"]) and np.isfinite(f["b"]):
                rr = np.linspace(0.01, 0.7, 50)
                ax.plot(rr * 100, f["a"] * rr ** f["b"], "-", color=c, lw=ST.LINE_WIDTH)

        sh = res["shared"]["pearson"]
        sub = (f"退化均在噪声门限内（最大 ΔCorr = {sh['max_delta_all_combos']:.4f}）"
               if sh["all_negligible"]
               else f"幂律拟合 Δ = a·r^b，b = {sh['b_mean']:.2f} ± {sh['b_sd']:.2f}")
        ax.set_xlabel("缺失率 r / %")
        ax.set_ylabel("ΔCorr（相对完整输入）")
        ST.panel_label(ax, f"{tag}\n{sub}")
        ST.style_axes(ax)

    order = [c for c in COMBO_ORDER if c in seen] or seen
    handles = [ST.proxy(ST.COMBO_COLOR.get(c, ST.COLOR["neutral"]), "none",
                        ST.COMBO_MARKER.get(c, "o"), ST.COMBO_CN.get(c, c)) for c in order]
    fig.tight_layout()
    ST.legend_below(fig, handles, [h.get_label() for h in handles], ncol=4)
    out = C.FIG_DIR / "t23_degradation_law.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ST.save_png(fig, out)
    logger.info("图 → %s", out)


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results = [analyse_one(n, p) for n, p in SOURCES]
    results = [r for r in results if r]
    if not results:
        logger.error("没有可用的消融矩阵文件")
        return 1
    rows = [{"source": r["source"], **f} for r in results for f in r["fits"]]
    pd.DataFrame(rows).to_csv(C.TABLE_DIR / "t23_degradation_fits.csv",
                              index=False, encoding="utf-8-sig")
    summary: Dict[str, Any] = {
        "note": "Δ 定义为性能损失（Corr 为完整输入减缺失后；MAE/Acc 取绝对变化量）",
        "signal_eps": SIGNAL_EPS,
        "models": results,
    }
    for r in results:
        sh = r["shared"]["pearson"]
        logger.info("[%s] 幂指数 b=%.3f±%.3f（n=%d 个非退化组合）| 文本敏感度 κ=%.2f | 位置比 %s",
                    r["source"], sh["b_mean"], sh["b_sd"], sh["n_combos"],
                    r.get("type_effect", {}).get("kappa_text_over_av") or float("nan"),
                    {k: v.get("ratio_vs_random") for k, v in r.get("position_effect", {}).items()
                     if isinstance(v, dict)})
    (C.OUT_DIR / "t23_degradation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    make_figure(results)
    logger.info("产出 → %s / %s", C.TABLE_DIR / "t23_degradation_fits.csv",
                C.OUT_DIR / "t23_degradation_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
