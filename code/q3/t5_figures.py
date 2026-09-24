"""Q3 阶段图表：典型解释卡、模态作用分布、留一扰动验证（PNG，论文用）。

版式约定：画布宽度锁定论文版心宽（A4 − 左右 3.17cm ≈ 5.77 in），
因此解释卡由原来的"多列横排"改为**单列纵向堆叠**，保证插入论文后字号不缩水。

数据来源（只读运行产物）：
  - output/q3/q3_predictions_explanations.csv           20 条解释卡字段
  - output/q3/q3_perturbation_summary.json              留一扰动汇总
  - output/q3/tables/t4_leave_one_out_perturbation.csv  逐样本扰动明细
  - output/q3/keyframes/*.jpg                           视觉关键帧

产出：output/q3/figures/*.png（样式与自检见 code/academic_style.py）
运行：python code/q3/t5_figures.py
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpecFromSubplotSpec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

ST.apply()

TEXT_RE = re.compile(r"^(?P<word>.*)#(?P<pos>\d+)\((?P<w>[\d.]+)\)$")
SPAN_RE = re.compile(r"^(?P<span>[\d.\-]+s|帧\d+)\((?P<w>[\d.]+)\)$")
MOD_CN: Dict[str, str] = dict(ST.MODALITY_CN)
MOD_COLOR: Dict[str, str] = dict(ST.MODALITY_COLOR)

CARD_IDS: Tuple[str, ...] = ("09", "17")
CARD_FIGSIZE: Tuple[float, float] = (ST.PAGE_WIDTH_IN, 6.5)
CARD_HEIGHT_RATIOS: Tuple[float, ...] = (1.15, 1.25, 1.00, 0.72)
RAW_TEXT_CHARS = 96               # 原始文本按此列宽折行，避免越出画布
PROTO_COLOR: Tuple[str, ...] = (ST.COLOR["text"], ST.COLOR["neutral"],
                                ST.COLOR["audio"], ST.COLOR["accent"])
PROTO_LABEL: Tuple[str, ...] = ("梯度证据", "随机 k 个", "最低 k 个", "整模态屏蔽")
LEGEND_Y = -0.06                   # 共享图例位置（先 tight_layout 再放图例）
BAR_LABEL_PAD = 0.012              # 数值标签离柱顶/误差棒上端的间距（数据单位）
PANEL_WSPACE = 0.42                # 面板间距：过小会让左面板的长标签顶到右面板标签
LABEL_EVERY_NTH = 2                # 逐样本图的编号标注间隔（保持横排正着，避免挤压）


# ---------------------------------------------------------------- 解析工具
def parse_evidence(field: str) -> List[Tuple[str, float]]:
    """解析 `词#位置(权重) | ...` 形式的证据字段 → [(词, 权重)]。"""
    out: List[Tuple[str, float]] = []
    for item in str(field).split("|"):
        m = TEXT_RE.match(item.strip())
        if m:
            out.append((m.group("word"), float(m.group("w"))))
    return out


def parse_span_evidence(field: str) -> List[Tuple[str, float]]:
    """解析 `1.20-1.40s(0.35) | ...` 或 `帧123(0.4)` 形式的证据字段。"""
    out: List[Tuple[str, float]] = []
    for item in str(field).split("|"):
        m = SPAN_RE.match(item.strip())
        if m:
            out.append((m.group("span"), float(m.group("w"))))
    return out


def duration_of_span(span: str, duration: float) -> Tuple[float, float]:
    """证据时段字符串 `a-bs` → 起止秒；帧号形式回落为 (0, 0)。"""
    if span.startswith("帧"):
        return 0.0, 0.0
    body = span.rstrip("s")
    a, b = body.split("-")
    return float(a), float(b)


# ---------------------------------------------------------------- 解释卡
def _card_frames(fig, gs, row: pd.Series) -> None:
    """(a) 视觉证据帧：三帧横排。"""
    frames = [f for f in str(row["keyframe_files"]).split(";") if f]
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.12)
    for i in range(3):
        ax = fig.add_subplot(sub[0, i])
        ax.set_xticks([])
        ax.set_yticks([])
        if i < len(frames):
            ax.imshow(plt.imread(C.Q3_FRAME_DIR / frames[i]))
        else:
            ax.text(0.5, 0.5, "该样本视觉模态整体缺失", ha="center", va="center",
                    fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["neutral"])
        if i == 0:
            ST.panel_label(ax, "(a) 视觉证据帧")


def _card_text_evidence(fig, gs, row: pd.Series) -> None:
    """(b) 文本关键证据条形图。"""
    ax = fig.add_subplot(gs[1])
    ev = parse_evidence(row["evidence_text"])
    if ev:
        words = [w for w, _ in ev][::-1]
        vals = [v for _, v in ev][::-1]
        ax.barh(np.arange(len(words)), vals, color=ST.COLOR["text"], height=0.6)
        ax.set_yticks(np.arange(len(words)), words)
        ax.set_xlabel("证据内相对权重")
        ax.set_xlim(0, max(vals) * 1.25)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, i, f"{v:.2f}", va="center",
                    fontsize=ST.NOTE_FONT_SIZE)
    ST.panel_label(ax, "(b) 文本关键证据")
    ST.corner_note(ax, f"逐位置遮蔽敏感度 top-{len(ev)}")
    ST.style_axes(ax, grid_axis="x")


def _card_modality(fig, gs, row: pd.Series) -> None:
    """(c) 模态作用程度。"""
    ax = fig.add_subplot(gs[2])
    contrib = [float(row["contrib_text"]), float(row["contrib_audio"]),
               float(row["contrib_vision"])]
    bars = ax.bar([MOD_CN[m] for m in C.MODALITIES], contrib, width=0.45,
                  color=[MOD_COLOR[m] for m in C.MODALITIES])
    for b, v in zip(bars, contrib):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center",
                fontsize=ST.NOTE_FONT_SIZE)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("作用程度")
    ST.panel_label(ax, "(c) 模态作用程度")
    ST.corner_note(ax, "因果遮蔽质量")
    ST.style_axes(ax)


def _card_timeline(fig, gs, row: pd.Series, duration: float) -> None:
    """(d) 证据在时间轴上的位置。"""
    ax = fig.add_subplot(gs[3])
    ax.set_xlim(0, duration)
    ax.set_ylim(-0.6, 1.9)
    ax.set_yticks([0.7, 0.2], ["语音时段", "视觉帧"], fontsize=ST.NOTE_FONT_SIZE)
    ax.axhline(0.7, color=ST.COLOR["faint"], lw=1.0)
    ax.axhline(0.2, color=ST.COLOR["faint"], lw=1.0)
    # 相邻时段很窄时权重数字会挤在一起 → 按时间排序后上下两行交错
    audio_ev = sorted(parse_span_evidence(row["evidence_audio"]),
                      key=lambda it: duration_of_span(it[0], duration)[0])
    for rank, (span, w) in enumerate(audio_ev):
        lo, hi = duration_of_span(span, duration)
        ax.add_patch(plt.Rectangle((lo, 0.5), max(hi - lo, duration * 0.005), 0.4,
                                   color=MOD_COLOR["audio"], alpha=0.35 + 0.5 * w))
        ax.text((lo + hi) / 2, 0.72 if rank % 2 == 0 else 1.45, f"{w:.2f}", ha="center",
                fontsize=ST.NOTE_FONT_SIZE - 1.5)
    v_ev = parse_span_evidence(row["evidence_vision"])
    v_weights = [w for _, w in v_ev] or [0.0, 0.0, 0.0]
    for f_no, w in zip(str(row["top_vision_frames"]).split(";"), v_weights):
        if not f_no:
            continue
        t = float(f_no) / max(float(row["fps"]), 1.0)
        ax.plot([t], [0.2], marker="v", ms=7, color=MOD_COLOR["vision"], alpha=0.5 + 0.5 * w)
    ax.set_xlabel("时间 / s")
    ST.panel_label(ax, "(d) 证据时间轴")
    ST.style_axes(ax, grid_axis=None)


def fig_card(row: pd.Series) -> Path:
    """单样本解释卡：视觉关键帧 + 文本证据 + 模态作用程度 + 证据时间轴。"""
    sid = str(row["id"])
    duration = float(row["duration_sec"] or 1.0)
    fig = plt.figure(figsize=CARD_FIGSIZE)
    gs = fig.add_gridspec(len(CARD_HEIGHT_RATIOS), 1, height_ratios=list(CARD_HEIGHT_RATIOS),
                          hspace=0.75, top=0.90)

    _card_frames(fig, gs, row)
    _card_text_evidence(fig, gs, row)
    _card_modality(fig, gs, row)
    _card_timeline(fig, gs, row, duration)

    fig.suptitle(
        f"样本 {sid}｜预测：{row['pred_polarity']}（强度 {row['pred_score']:+.2f}，置信度 "
        f"{row['confidence']:.2f}）｜主导模态：{MOD_CN[str(row['main_modality'])]}",
        fontsize=ST.PANEL_LABEL_SIZE, y=0.985)
    raw = textwrap.fill("原始文本：" + textwrap.shorten(str(row["raw_text"]), 190),
                        RAW_TEXT_CHARS)
    fig.text(0.01, 0.015, raw, fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["ink"], va="bottom")
    return ST.save_png(fig, C.Q3_FIG_DIR / f"fig_q3_explanation_card_{sid}.png")


# ---------------------------------------------------------------- 汇总图
def fig_contribution(df: pd.DataFrame) -> Path:
    """左：20 条样本的三模态作用程度堆叠条；右：证据集中度对比。"""
    d = df.sort_values("contrib_text").reset_index(drop=True)
    # 两面板标签之间要留出间隙：wspace 过小会让 (a) 的长标签顶到 (b) 的标签前
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2),
                             gridspec_kw={"wspace": PANEL_WSPACE})
    ax = axes[0]
    x = np.arange(len(d))
    bottom = np.zeros(len(d))
    for m in C.MODALITIES:
        v = d[f"contrib_{m}"].to_numpy()
        ax.bar(x, v, bottom=bottom, color=MOD_COLOR[m], width=0.75)
        bottom += v
    # 编号保持横排（正着）；20 个编号横排会挤在一起，故隔条标注一次
    ticks = x[::LABEL_EVERY_NTH]
    ax.set_xticks(ticks, [d["id"].iloc[i] for i in ticks],
                  fontsize=ST.TICK_LABEL_SIZE - 1.0)
    ax.set_xlabel("附件4 样本编号（按文本升序，隔条标注）")
    ax.set_ylabel("模态作用程度")
    ax.set_ylim(0, 1.0)
    ST.panel_label(ax, "(a) 逐样本作用程度构成")
    ST.style_axes(ax)

    ax = axes[1]
    conc = [d[f"conc_{m}"].mean() for m in C.MODALITIES]
    err = [d[f"conc_{m}"].std(ddof=1) for m in C.MODALITIES]
    bars = ax.bar([MOD_CN[m] for m in C.MODALITIES], conc, yerr=err, width=0.5,
                  color=[MOD_COLOR[m] for m in C.MODALITIES], capsize=3)
    # 数值标签放在误差棒上端之外（放柱顶会压在误差棒上）
    for b, v, e in zip(bars, conc, err):
        ax.text(b.get_x() + b.get_width() / 2, v + e + BAR_LABEL_PAD, f"{v:.3f}",
                ha="center", fontsize=ST.NOTE_FONT_SIZE)
    ax.set_ylim(0, (max(conc) + max(err)) * 1.20)
    ax.set_ylabel("证据集中度 1−归一化熵")
    ST.panel_label(ax, "(b) 各模态集中度")
    ST.style_axes(ax)

    handles = [ST.proxy(MOD_COLOR[m], "none", "s", MOD_CN[m]) for m in C.MODALITIES]
    fig.tight_layout()
    ST.legend_below(fig, handles, [h.get_label() for h in handles], ncol=3, y=LEGEND_Y)
    return ST.save_png(fig, C.Q3_FIG_DIR / "fig_q3_modality_contribution.png")


def fig_perturbation(summary: Dict[str, Any], detail: pd.DataFrame) -> Path:
    """留一扰动：四种协议的影响强度 + 逐样本对照。"""
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    ax = axes[0]
    protos = [("evidence_grad", "梯度证据 top-k"), ("random", "随机 k 个"),
              ("lowest_grad", "最低 k 个"), ("modality_drop", "整模态屏蔽")]
    vals = [summary["mean_dreg"][k] for k, _ in protos]
    errs = [float(detail[f"dreg_{k}"].std(ddof=1)) / np.sqrt(len(detail)) for k, _ in protos]
    bars = ax.bar(PROTO_LABEL, vals, yerr=errs, capsize=3, width=0.55,
                  color=list(PROTO_COLOR))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + BAR_LABEL_PAD, f"{v:.3f}",
                ha="center", fontsize=ST.NOTE_FONT_SIZE)
    ax.set_ylabel("情感强度变化 |Δŷ|")
    ax.set_ylim(0, (max(vals) + max(errs)) * 1.18)
    ST.panel_label(ax, "(a) 留一遮蔽协议对比")
    ST.corner_note(ax, f"k={summary['k']}，n={summary['n']}")
    ST.style_axes(ax)

    ax = axes[1]
    ax.scatter(detail["dreg_random"], detail["dreg_evidence_grad"], s=12, alpha=0.6,
               color=ST.COLOR["text"])
    lim = float(max(detail["dreg_evidence_grad"].max(), detail["dreg_random"].max()) * 1.05)
    ax.plot([0, lim], [0, lim], ls="--", lw=1.0, color=ST.COLOR["neutral"])
    ax.set_xlabel("随机遮蔽 |Δŷ|")
    ax.set_ylabel("梯度证据遮蔽 |Δŷ|")
    ST.panel_label(ax, "(b) 逐样本对照")
    ST.inside_note(ax, "y = x 上方＝证据遮蔽影响更大")
    ST.style_axes(ax)

    handles = [ST.proxy(PROTO_COLOR[i], "none", "s", PROTO_LABEL[i]) for i in range(len(protos))]
    handles.append(ST.proxy(ST.COLOR["neutral"], "--", "", "y = x（等价线）"))
    fig.tight_layout()
    ST.legend_below(fig, handles, [h.get_label() for h in handles], ncol=5, y=LEGEND_Y)
    return ST.save_png(fig, C.Q3_FIG_DIR / "fig_q3_perturbation.png")


def main() -> int:
    C.Q3_FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.Q3_EXPLAIN_CSV, dtype={"id": str})
    summary = json.loads(C.Q3_PERTURB_SUMMARY.read_text(encoding="utf-8"))
    detail = pd.read_csv(C.Q3_PERTURB_CSV)

    outs: List[Path] = []
    for sid in CARD_IDS:
        sub = df[df["id"] == sid]
        if not sub.empty:
            outs.append(fig_card(sub.iloc[0]))
    outs.append(fig_contribution(df))
    outs.append(fig_perturbation(summary, detail))
    print("图已生成:")
    for p in outs:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
