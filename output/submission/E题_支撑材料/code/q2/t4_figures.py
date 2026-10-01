"""Q2 阶段图表：全量档消融矩阵、模态可用性、门控分化、缺失严重度、检测判据标定。

数据来源（只读运行产物，不重算）：
  - output/q2/full_metrics.json                全量档指标（基线 + 平凡基线）
  - output/q2/tables/t5_ablation_matrix.csv    32 组消融矩阵（类型×时长 + 位置）
  - output/q2/tables/t5_train_history.csv      逐轮训练/验证历史
  - output/q2/tables/t6_modality_availability.csv  单/双模态可用性实验
  - output/q2/tables/t6_linear_probe.csv       各模态线性探针上限
  - output/q2/tables/t6_gate_vs_missing.csv    门控 vs 视听可用率
  - output/q2/tables/t6_error_by_severity.csv  按自然缺失严重度的错误率
  - output/q2/tables/t1b_feature_compare*.csv  检测判据分布（基线/附件3）

产出：output/q2/figures/*.png（画布锁版心宽，样式与自检见 code/academic_style.py）
运行：python code/q2/t4_figures.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t4_figures")

ST.apply()

TYPE_ORDER: List[str] = ["T", "A", "V", "TA", "TV", "AV", "TAV"]
TYPE_LABEL: Dict[str, str] = dict(ST.COMBO_CN)
TYPE_COLOR: Dict[str, str] = dict(ST.COMBO_COLOR)
SPAN_LABEL: Dict[str, str] = dict(ST.POSITION_CN)
AVAIL_LABEL: Dict[str, str] = {
    "ALL": "全部", "T_only": "仅文本", "A_only": "仅音频", "V_only": "仅视觉",
    "T+A": "文本+音频", "T+V": "文本+视觉", "A+V": "音频+视觉", "none": "全部屏蔽",
}
# 各面板纵轴范围（固定量程便于跨面板比较，避免自动缩放放大微小差异）
YLIM_DEGRADE: Dict[str, Tuple[float, float]] = {"acc": (0.42, 0.70), "mae": (0.58, 0.82)}
YLIM_SPAN_ACC: Tuple[float, float] = (0.55, 0.69)
YLIM_AVAIL: Tuple[float, float] = (0.0, 0.75)
LEGEND_NCOL_WIDE = 5
LEGEND_NCOL_NARROW = 2
# 三联内容改 2 行布局：(a)(b) 上行两列、(c) 下行跨两列。单行三联时每个面板只有
# 31 mm 宽，而 (a) 右轴刻度 + (b) 左轴刻度 + (b) 轴标题必须挤在 26 mm 的缝里
# （曾直接重叠）；改 2 行后面板宽 66 mm，横向条形也有整版心宽的舒展空间。
GATE_WSPACE = 0.50                 # 上行两列的缝：(a) 右轴刻度 + (b) 左刻度 + 轴标题
GATE_HSPACE = 0.55                 # 上下两行的留白：(a) 的 x 轴标题与 (c) 的标题要分开
GATE_HEIGHT_RATIOS = (1.0, 0.86)   # 上行曲线 / 下行横向条形
GATE_FIGSIZE: Tuple[float, float] = (float(ST.PAGE_WIDTH_IN), 4.10)
BAR_LABEL_PAD = 0.006
# 共享图例用的短标签：完整标签加长图例会撑破版心宽（tight bbox 会横向溢出）
LEGEND_SHORT: Dict[str, str] = {
    "T": "文本缺失", "A": "音频缺失", "V": "视觉缺失",
    "TA": "文本+音频", "TV": "文本+视觉", "AV": "音频+视觉", "TAV": "三模态段级",
}
SEV_LAST_HI = 150                  # 严重度分箱右端裁剪值（与 t6 口径一致）
HIST_HEADROOM = 1.32               # 直方图顶端留白倍数（给判据说明留出空白带）


def _baseline(abl: pd.DataFrame) -> pd.Series:
    return abl[abl["dim"] == "baseline"].iloc[0]


def _panel(ax, tag: str, grid_axis: str = "y") -> None:
    """统一收尾：面板标签 + 坐标轴规范。"""
    ST.panel_label(ax, tag)
    ST.style_axes(ax, grid_axis=grid_axis)


def _sev_label(lo: float, hi: float) -> str:
    """严重度分箱短标签：左端 0 → `≤hi`，右端超限 → `≥lo`，其余 `lo–hi`。"""
    if lo <= 0:
        return f"≤{int(hi)}"
    if hi > SEV_LAST_HI:
        return f"≥{int(lo)}"
    return f"{int(lo)}–{int(hi)}"


def fig_degradation_curves(abl: pd.DataFrame, trivial: Dict[str, float]) -> Path:
    """7 类缺失 × 4 档时长的性能退化曲线（分类 Acc / 回归 MAE）。"""
    base = _baseline(abl)
    grid = abl[abl["dim"] == "type_x_ratio"]
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    for ax, key, ylabel in ((axes[0], "acc", "Accuracy"), (axes[1], "mae", "MAE")):
        for t in TYPE_ORDER:
            sub = grid[grid["condition"] == t].sort_values("ratio")
            ax.plot(sub["ratio"] * 100, sub[key], marker=ST.COMBO_MARKER[t],
                    ls=ST.COMBO_LINESTYLE[t], ms=ST.MARKER_SIZE, lw=ST.LINE_WIDTH,
                    color=TYPE_COLOR[t])
        ax.axhline(base[key], ls="--", lw=1.0, color=ST.COLOR["neutral"])
        ax.set_xlabel("缺失时长（占有效位置比例 / %）")
        ax.set_ylabel(ylabel)
        ax.set_xticks([10, 30, 50, 70])
        ax.set_ylim(*YLIM_DEGRADE[key])
    axes[0].axhline(trivial["acc"], ls=":", lw=1.0, color=ST.COLOR["faint"])
    axes[1].axhline(trivial["mae_mean_pred"], ls=":", lw=1.0, color=ST.COLOR["faint"])
    _panel(axes[0], "(a) 缺失率与 Accuracy")
    _panel(axes[1], "(b) 缺失率与 MAE")
    handles = [ST.proxy(TYPE_COLOR[t], ST.COMBO_LINESTYLE[t], ST.COMBO_MARKER[t],
                        LEGEND_SHORT[t]) for t in TYPE_ORDER]
    handles += [ST.proxy(ST.COLOR["neutral"], "--", "", f"完整输入基线（{base['acc']:.3f}）"),
                ST.proxy(ST.COLOR["faint"], ":", "", f"多数类基线（{trivial['acc']:.3f}）"),
                ST.proxy(ST.COLOR["faint"], ":", "", f"均值回归基线（{trivial['mae_mean_pred']:.3f}）")]
    # 10 项图例分 5 列会横向溢出画布，改用 4 列；先排版再放图例，避免 x 轴标题被压
    fig.tight_layout()
    ST.legend_below(fig, handles, [h.get_label() for h in handles], ncol=4)
    return ST.save_png(fig, C.FIG_DIR / "fig_q2_degradation_curves.png")


def fig_position_availability(abl: pd.DataFrame, avail: pd.DataFrame,
                              probe: pd.DataFrame) -> Path:
    """左：缺失位置（头/中/尾）对比；右：单/双模态可用性 + 线性探针上限。"""
    base = _baseline(abl)
    spans = abl[abl["dim"] == "span"].copy()
    spans["order"] = spans["span"].map({"head": 0, "mid": 1, "tail": 2})
    spans = spans.sort_values("order").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    ax = axes[0]
    labels = ["完整输入"] + [SPAN_LABEL[s] for s in spans["span"]]
    accs = [base["acc"]] + spans["acc"].tolist()
    ax.bar(np.arange(len(labels)), accs, width=ST.BAR_WIDTH,
           color=[ST.COLOR["neutral"]] + list(ST.POSITION_COLOR))
    for i, v in enumerate(accs):
        ax.text(i, v + BAR_LABEL_PAD, f"{v:.3f}", ha="center", fontsize=ST.NOTE_FONT_SIZE)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(*YLIM_SPAN_ACC)
    # (b) 面板有 x 轴标题而 (a) 没有，会让 (a) 下方多出一整行空白（图例锚定到全图
    # 最下方文字）→ 把标题里的条件下移为 x 轴标题，两个面板底部文字层数对齐
    ax.set_xlabel("文本缺失 30%")
    _panel(ax, "(a) 缺失位置对比")

    # 8 个模态组合的长标签在版心宽下会互相挤压 → 改用横向条形
    ax = axes[1]
    order = [a for a in AVAIL_LABEL if a in set(avail["available"])]
    av = avail.set_index("available").loc[order]
    probe_map = dict(zip(probe["modality"], probe["pearson"]))
    probe_vals = [probe_map.get({"T_only": "text", "A_only": "audio",
                                 "V_only": "vision"}.get(k, ""), np.nan) for k in order]
    y = np.arange(len(order))
    h = 0.36
    ax.barh(y + h / 2, av["acc"], h, color=ST.COLOR["audio"])
    ax.barh(y - h / 2, probe_vals, h, color=ST.COLOR["text"])
    ax.set_yticks(y, [AVAIL_LABEL[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlabel("指标值")
    ax.set_xlim(*YLIM_AVAIL)
    _panel(ax, "(b) 模态可用性", grid_axis="x")
    handles = [ST.proxy(ST.COLOR["audio"], "-", "s", "模型 Accuracy"),
               ST.proxy(ST.COLOR["text"], "-", "s", "单模态线性探针 Pearson")]
    fig.tight_layout()
    ST.legend_below(fig, handles, [x.get_label() for x in handles], ncol=LEGEND_NCOL_NARROW)
    return ST.save_png(fig, C.FIG_DIR / "fig_q2_position_availability.png")


def fig_train_gate_severity(hist: pd.DataFrame, gate: pd.DataFrame,
                            sev: pd.DataFrame) -> Path:
    """上行：(a) 逐轮训练/验证曲线、(b) 门控随视听可用率变化；下行：(c) 按缺失严重度的错误率。"""
    fig, panels = plt.subplot_mosaic(
        [["a", "b"], ["c", "c"]],
        figsize=GATE_FIGSIZE,
        gridspec_kw={"wspace": GATE_WSPACE, "hspace": GATE_HSPACE,
                     "height_ratios": list(GATE_HEIGHT_RATIOS)},
    )
    ax = panels["a"]
    ax.plot(hist["epoch"], hist["train_loss"], marker="o", ms=ST.MARKER_SIZE, lw=ST.LINE_WIDTH,
            color=ST.COLOR["text"])
    ax.set_xlabel("轮次")
    ax.set_ylabel("损失", color=ST.COLOR["text"])
    ax2 = ax.twinx()
    ax2.plot(hist["epoch"], hist["valid_acc"], marker="s", ms=ST.MARKER_SIZE, lw=ST.LINE_WIDTH,
             color=ST.COLOR["audio"])
    # 右轴标题与 (b) 面板的左轴标题共处一条窄缝，会跨轴重叠 → 不写轴标题，
    # 改由图例文案「Accuracy（右轴）」+ 右轴蓝色刻度共同指认，并把刻度标签收紧到轴边
    ax2.tick_params(axis="y", pad=1.5)
    ax2.spines["top"].set_visible(False)
    best_ep = int(hist.loc[hist["valid_acc"].idxmax(), "epoch"])
    ax.axvline(best_ep, ls=":", lw=1.0, color=ST.COLOR["neutral"])
    _panel(ax, f"(a) 训练历史（最优第 {best_ep} 轮）")

    ax = panels["b"]
    keep = gate["av_keep_rate"] * 100
    for mod in C.MODALITIES:
        ax.plot(keep, gate[f"gate_{mod}"], marker=ST.COMBO_MARKER[mod[0].upper()],
                ms=ST.MARKER_SIZE, lw=ST.LINE_WIDTH, color=ST.MODALITY_COLOR[mod])
    ax.set_xlabel("视听模态保留率 / %")
    ax.set_ylabel("门控权重")
    ax.tick_params(axis="y", pad=1.5)
    _panel(ax, "(b) 门控随可用率变化")

    # 5 个分箱标签横排会互相挤压 → 改用横向条形；跨两列后条形舒展
    ax = panels["c"]
    ypos = np.arange(len(sev))
    bars = ax.barh(ypos, sev["error_rate"], color=ST.COLOR["accent"], height=0.62)
    ax.set_yticks(ypos, [_sev_label(lo, hi) for lo, hi in zip(sev["valid_pos_lo"],
                                                              sev["valid_pos_hi"])])
    ax.invert_yaxis()
    # 顶部多留白：否则 (c) 的标题会贴住第一行分箱标签（实测仅 0.5 mm）
    ax.set_ylim(len(sev) - 0.4, -0.9)
    ax.set_xlabel("错误率")
    ax.set_xlim(0, float(sev["error_rate"].max()) * 1.30)
    for rect, n in zip(bars, sev["n"]):
        ax.text(rect.get_width() + 0.008, rect.get_y() + rect.get_height() / 2,
                f"n={int(n)}", va="center", fontsize=ST.NOTE_FONT_SIZE)
    _panel(ax, "(c) 缺失严重度与错误率", grid_axis="x")

    handles = [ST.proxy(ST.COLOR["text"], "-", "o", "损失"),
               ST.proxy(ST.COLOR["audio"], "-", "s", "Accuracy（右轴）")]
    handles += [ST.proxy(ST.MODALITY_COLOR[m], ST.COMBO_LINESTYLE[m[0].upper()],
                         ST.COMBO_MARKER[m[0].upper()], f"{ST.MODALITY_CN[m]}门控")
                for m in C.MODALITIES]
    fig.tight_layout()
    ST.legend_below(fig, handles, [x.get_label() for x in handles], ncol=LEGEND_NCOL_WIDE)
    return ST.save_png(fig, C.FIG_DIR / "fig_q2_train_gate_severity.png")


def fig_detector(base: pd.DataFrame, a3: pd.DataFrame) -> Path:
    """检测判据标定：零区段数与有效位置数的基线/附件3 分布对比。"""
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    bins_seg = np.arange(1.5, 11.5, 1.0)
    ax = axes[0]
    ax.hist(base["seg_a"], bins=bins_seg, density=True, alpha=0.6, color=ST.COLOR["audio"])
    ax.hist(a3["seg_a"], bins=bins_seg, density=True, alpha=0.6, color=ST.COLOR["text"])
    ax.axvline(2.5, ls="--", lw=1.0, color=ST.COLOR["ink"])
    # 直方图顶端留白，把判据说明放进留白带，避免文字压在柱子上
    ax.set_ylim(0, ax.get_ylim()[1] * HIST_HEADROOM)
    ST.inside_note(ax, "判据阈值 >2", x=0.34, y=0.92, ha="left")
    ax.set_xlabel("音频零区段数")
    ax.set_ylabel("概率密度")
    _panel(ax, "(a) 零区段数分布")

    ax = axes[1]
    bins_nz = np.arange(0, 55, 3.0)
    ax.hist(base["nz_a"], bins=bins_nz, density=True, alpha=0.6, color=ST.COLOR["audio"])
    ax.hist(a3["nz_a"], bins=bins_nz, density=True, alpha=0.6, color=ST.COLOR["text"])
    ax.axvline(base["nz_a"].quantile(0.05), ls="--", lw=1.0, color=ST.COLOR["ink"])
    ax.set_ylim(0, ax.get_ylim()[1] * HIST_HEADROOM)
    ST.inside_note(ax, "基线 P5", x=0.30, y=0.92, ha="left")
    ax.set_xlabel("音频有效位置数")
    ax.set_ylabel("概率密度")
    _panel(ax, "(b) 有效位置数分布")

    handles = [ST.proxy(ST.COLOR["audio"], "-", "s", f"附件2 基线（误报 0%，n={len(base)}）"),
               ST.proxy(ST.COLOR["text"], "-", "s", f"附件3（n={len(a3)}）")]
    fig.tight_layout()
    ST.legend_below(fig, handles, [x.get_label() for x in handles], ncol=LEGEND_NCOL_NARROW)
    return ST.save_png(fig, C.FIG_DIR / "fig_q2_detector_calibration.png")


def _frozen_metrics() -> Dict[str, float]:
    """冻特征主干（main）完整输入验证集的四项指标，供"冻特征 vs 微调"图使用。

    **不硬编码**：优先取 t18 超级集成的 main 单模记录（与最终提交口径同源、四项齐全）；
    该文件缺失时回落 `full_metrics.json` 并告警（后者未保存加权 F1，用宏 F1 顶替）。
    """
    if C.T18_METRICS.exists():
        for r in json.loads(C.T18_METRICS.read_text(encoding="utf-8")).get("records", []):
            if r.get("combo") == "main" and r.get("kind") == "single":
                return {"Acc-3": r["argmax_acc"] * 100, "加权F1-3": r["argmax_f1_weighted"] * 100,
                        "MAE": r["argmax_mae"], "Corr": r["argmax_pearson"]}
    best = json.loads(C.FULL_METRICS.read_text(encoding="utf-8"))["train"]["best"]
    logger.warning("未找到 %s 的 main 记录 → 图 (b) 的加权 F1 用宏 F1 顶替，口径与正文不符；"
                   "请先运行 code/q2/t18_super_ensemble.py", C.T18_METRICS.name)
    return {"Acc-3": best["acc"] * 100, "加权F1-3": best["f1_macro"] * 100,
            "MAE": best["mae"], "Corr": best["pearson"]}


def fig_finetune_vs_frozen(ft: Dict[str, Any], literature: pd.DataFrame,
                           frozen: Dict[str, float]) -> Path:
    """冻特征 vs 微调文本 BERT vs 文献基准（四个指标，2×2 网格）。

    文献行（MulT / MISA）来自 MMSA 复现框架 `results/result-stat.md`（CMU-MOSEI），
    其训练集为官方 16326 条、评测集为官方 test 4659；我们为赛题 3395 条训练、728 验证，
    **口径不同，仅作位置参照**（图内以空心柱区分）。

    `frozen` 由 `_frozen_metrics()` 提供（从产物读取，不写死数值）。
    """
    b = ft["best"]["metrics"]
    ours = {
        "冻特征 MAT": dict(frozen),
        "微调文本 BERT": {"Acc-3": b["acc"] * 100, "加权F1-3": b["f1_weighted"] * 100,
                      "MAE": b["mae"], "Corr": b["pearson"]},
    }
    lit = {r["model"]: {"Acc-3": r["acc3"], "加权F1-3": r["f1_3"], "MAE": r["mae"],
                        "Corr": r["corr"]} for _, r in literature.iterrows()}
    all_models = list(ours) + list(lit)
    colors = {"冻特征 MAT": ST.COLOR["audio"], "微调文本 BERT": ST.COLOR["text"]}

    fig, axes = plt.subplots(2, 2, figsize=ST.grid(2, 2))
    panels = (("Acc-3", "(a) Acc-3"), ("加权F1-3", "(b) 加权 F1-3"),
              ("MAE", "(c) MAE"), ("Corr", "(d) Pearson Corr"))
    for ax, (key, tag) in zip(axes.ravel(), panels):
        vals, cols, edges = [], [], []
        for name in all_models:
            src = ours.get(name) or lit[name]
            vals.append(src[key])
            base_color = colors.get(name, "#FFFFFF")
            cols.append(base_color)
            edges.append(base_color if name in ours else ST.COLOR["neutral"])
        bars = ax.bar(np.arange(len(all_models)), vals, width=ST.BAR_WIDTH,
                      color=cols, edgecolor=edges, linewidth=1.2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{v:.2f}" if key in ("Acc-3", "加权F1-3") else f"{v:.3f}",
                    ha="center", fontsize=ST.NOTE_FONT_SIZE)
        ax.set_xticks(np.arange(len(all_models)),
                      [n.replace(" ", "\n") for n in all_models], fontsize=ST.NOTE_FONT_SIZE)
        ax.set_ylabel(key)
        ax.set_ylim(0, max(vals) * 1.20)
        _panel(ax, tag)
    fig.text(0.5, -0.03, "实心＝本赛题数据（3395 训练 / 728 验证）；"
             "空心＝文献基准（16326 / 官方 test，口径不同）",
             ha="center", fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["ink"])
    fig.tight_layout()
    return ST.save_png(fig, C.FIG_DIR / "fig_q2_finetune_vs_frozen.png")


def main() -> int:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads(C.FULL_METRICS.read_text(encoding="utf-8"))
    abl = pd.read_csv(C.ABLATION_CSV)
    hist = pd.read_csv(C.TRAIN_LOG_CSV)
    avail = pd.read_csv(C.AVAILABILITY_CSV)
    probe = pd.read_csv(C.PROBE_CSV)
    gate = pd.read_csv(C.GATE_CURVE_CSV)
    sev = pd.read_csv(C.SEVERITY_CSV)
    base = pd.read_csv(C.TABLE_DIR / "t1b_feature_compare.csv")
    a3 = pd.read_csv(C.TABLE_DIR / "t1b_feature_compare_a3.csv")

    outs = [
        fig_degradation_curves(abl, metrics["trivial_baseline"]),
        fig_position_availability(abl, avail, probe),
        fig_train_gate_severity(hist, gate, sev),
        fig_detector(base, a3),
    ]
    if C.T7_FT_METRICS.exists() and C.LITERATURE_REF_CSV.exists():
        outs.append(fig_finetune_vs_frozen(
            json.loads(C.T7_FT_METRICS.read_text(encoding="utf-8")),
            pd.read_csv(C.LITERATURE_REF_CSV), _frozen_metrics()))
    print("图已生成:")
    for p in outs:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
