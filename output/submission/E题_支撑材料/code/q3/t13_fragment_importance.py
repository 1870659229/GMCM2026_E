"""Q3 补充图：主要参考模态内局部片段重要性分布（赛题 Q3-(3) 逐字要求）。

(a) 三模态证据片段 top-1 占比的跨样本分布（箱线 + 抖动散点，n=20）；
(b) 主要参考模态（文本，20/20 主导）词级重要性的 top-k 累计贡献曲线
    （均值与四分位带；标注 k=5 中位数）。

数据来源（只读运行产物）：
  - output/q3/q3_predictions_explanations.csv           证据片段（文本 top-5 / 语音·视觉 top-3）
  - output/q3/q3_predictions_explanations_wordlevel.csv 文本全词级重要性
产出：
  - output/q3/figures/fig_q3_fragment_importance.png
  - output/q3/tables/t13_fragment_importance.csv
运行：python code/q3/t13_fragment_importance.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

ST.apply()

WEIGHT_RE = re.compile(r"\((?P<w>[\d.]+)\)$")
WORDLEVEL_RE = re.compile(r"^(?P<word>.*)#(?P<w>[\d.]+)$")
MOD_CN: Dict[str, str] = dict(ST.MODALITY_CN)
MOD_COLOR: Dict[str, str] = dict(ST.MODALITY_COLOR)
TOP_K_MAX = 12                     # (b) 面板横轴上限：词数最短的样本也有 8 词，12 覆盖 16/18 条
JITTER_W = 0.06                    # (a) 面板散点横向抖动半宽
BOX_WIDTH = 0.45


def parse_weights(field: str) -> List[float]:
    """解析 `xxx(0.39) | yyy(0.31)` 形式的证据字段 → 权重列表。"""
    out: List[float] = []
    for item in str(field).split("|"):
        m = WEIGHT_RE.search(item.strip())
        if m:
            out.append(float(m.group("w")))
    return out


def parse_wordlevel(field: str) -> List[float]:
    """解析 `wear#0.35 | these#0.11` 形式的全词级字段 → 按原序权重列表。"""
    out: List[float] = []
    for item in str(field).split("|"):
        m = WORDLEVEL_RE.match(item.strip())
        if m:
            out.append(float(m.group("w")))
    return out


def top1_of(field: str) -> float:
    ws = parse_weights(field)
    return ws[0] if ws else np.nan


def cum_of(field: str, k: int) -> float:
    ws = parse_weights(field)
    return float(np.sum(ws[:k])) if len(ws) >= k else np.nan


def normalize_id(s: pd.Series) -> pd.Series:
    """id 统一为两位字符串（两个 CSV 中 "07" 可能被 pandas 推断成 int 7）。"""
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(2)


def wordlevel_map(dfw: pd.DataFrame) -> Dict[str, str]:
    """id → 词级证据串；wordlevel 表仅 18/20 条（缺 7、18），缺失返回空串。"""
    return (dfw.assign(id=normalize_id(dfw["id"]))
            .set_index("id")["evidence_text_words"].to_dict())


def build_detail(df: pd.DataFrame, dfw: pd.DataFrame) -> pd.DataFrame:
    """逐样本片段重要性明细表（df 主表 + dfw 词级表按 id 对齐）。"""
    wl = wordlevel_map(dfw)
    df = df.assign(id=normalize_id(df["id"]))
    rows: List[Dict[str, object]] = []
    for _, r in df.iterrows():
        tw = parse_wordlevel(wl.get(r["id"], ""))
        rows.append({
            "id": r["id"],
            "main_modality": r["main_modality"],
            "n_text_words": len(tw),
            "text_top1": tw[0] if tw else np.nan,
            "text_top1_word": (str(r["evidence_text"]).split("|")[0].split("#")[0].strip()
                               if tw else ""),
            "text_top5_cum": float(np.sum(tw[:5])) if len(tw) >= 5 else np.nan,
            "audio_top1": top1_of(r["evidence_audio"]),
            "audio_top3_cum": cum_of(r["evidence_audio"], 3),
            "vision_top1": top1_of(r["evidence_vision"]),
            "vision_top3_cum": cum_of(r["evidence_vision"], 3),
        })
    return pd.DataFrame(rows)


def cumulative_curves(df: pd.DataFrame, dfw: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """每条样本的词级归一化累计贡献曲线，形状 (n_samples, TOP_K_MAX)。"""
    wl = wordlevel_map(dfw)
    df = df.assign(id=normalize_id(df["id"]))
    curves = np.full((len(df), TOP_K_MAX), np.nan)
    missing: List[str] = []
    for i, (_, r) in enumerate(df.iterrows()):
        ws = sorted(parse_wordlevel(wl.get(r["id"], "")), reverse=True)
        if not ws:
            missing.append(str(r["id"]))
            continue
        total = float(np.sum(ws))
        if total <= 0:
            continue
        cum = np.cumsum(ws) / total
        k = min(TOP_K_MAX, len(cum))
        curves[i, :k] = cum[:k]
    return curves, missing


def fig_fragment(detail: pd.DataFrame, curves: np.ndarray) -> Path:
    """双面板：(a) top-1 占比分布；(b) 文本 top-k 累计贡献曲线。"""
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2),
                             gridspec_kw={"wspace": 0.42})

    # ---- (a) 三模态 top-1 片段占比分布 ----
    ax = axes[0]
    groups = [detail[f"{m}_top1"].dropna().to_numpy() for m in C.MODALITIES]
    ax.boxplot(groups, patch_artist=True, widths=BOX_WIDTH,
               medianprops={"color": "black", "linewidth": 1.2},
               boxprops={"facecolor": "none"},
               whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8})
    rng = np.random.default_rng(42)
    for j, (vals, m) in enumerate(zip(groups, C.MODALITIES), start=1):
        x = j + rng.uniform(-JITTER_W, JITTER_W, len(vals))
        ax.scatter(x, vals, s=14, color=MOD_COLOR[m], alpha=0.75, zorder=3)
    ax.set_xticks(range(1, len(C.MODALITIES) + 1),
                  [MOD_CN[m] for m in C.MODALITIES])
    ax.set_ylabel("证据内 top-1 片段占比")
    ax.set_ylim(0, 1.0)
    ST.panel_label(ax, "(a) 各模态证据片段重要性分布")
    ST.style_axes(ax)

    # ---- (b) 主要参考模态（文本）词级 top-k 累计贡献 ----
    ax = axes[1]
    ks = np.arange(1, TOP_K_MAX + 1)
    med = np.nanmedian(curves, axis=0)
    q1 = np.nanpercentile(curves, 25, axis=0)
    q3 = np.nanpercentile(curves, 75, axis=0)
    ax.fill_between(ks, q1, q3, color=MOD_COLOR["text"], alpha=0.22,
                    label="四分位距")
    ax.plot(ks, med, color=MOD_COLOR["text"], marker="o", markersize=3,
            linewidth=1.4, label="中位数")
    k5 = float(med[4])
    ax.axvline(5, color=ST.COLOR["neutral"], linewidth=0.8, linestyle="--")
    ax.annotate(f"top-5 累计 {k5:.2f}", xy=(5, k5),
                xytext=(6.6, k5 - 0.16), fontsize=ST.NOTE_FONT_SIZE,
                arrowprops={"arrowstyle": "-", "linewidth": 0.7,
                            "color": ST.COLOR["neutral"]})
    ax.set_xlabel("词级重要性排名 k（降序）")
    ax.set_ylabel("top-k 累计贡献占比")
    ax.set_xlim(0.5, TOP_K_MAX + 0.5)
    ax.set_ylim(0, 1.02)
    ST.panel_label(ax, "(b) 主要参考模态（文本）词级累计贡献")
    ST.style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    ST.legend_below(fig, handles, labels, ncol=2)
    return ST.save_png(fig, C.Q3_FIG_DIR / "fig_q3_fragment_importance.png")


def print_stats(detail: pd.DataFrame) -> None:
    """打印论文引用用的关键统计量（含 Mann-Whitney U 检验）。"""
    for m in C.MODALITIES:
        v = detail[f"{m}_top1"].dropna()
        print(f"  {MOD_CN[m]} top-1: 中位数 {v.median():.3f} "
              f"[Q1 {v.quantile(0.25):.3f}, Q3 {v.quantile(0.75):.3f}] (n={len(v)})")
    t5 = detail["text_top5_cum"].dropna()
    print(f"  文本 top-5 累计: 中位数 {t5.median():.3f} "
          f"[Q1 {t5.quantile(0.25):.3f}, Q3 {t5.quantile(0.75):.3f}]")
    try:
        from scipy.stats import mannwhitneyu
        for m in ("audio", "vision"):
            u, p = mannwhitneyu(detail["text_top1"].dropna(),
                                detail[f"{m}_top1"].dropna(),
                                alternative="greater")
            print(f"  Mann-Whitney U 文本 > {MOD_CN[m]}: p = {p:.4f}")
    except ImportError:
        print("  (scipy 不可用，跳过显著性检验)")


def main() -> None:
    df = pd.read_csv(C.Q3_EXPLAIN_CSV, encoding="utf-8-sig")
    dfw_path = C.Q3_OUT_DIR / "q3_predictions_explanations_wordlevel.csv"
    dfw = pd.read_csv(dfw_path, encoding="utf-8-sig")
    detail = build_detail(df, dfw)
    curves, missing = cumulative_curves(df, dfw)
    if missing:
        print(f"  注意: {len(missing)} 条样本无词级证据（wordlevel 表缺 {','.join(missing)}），"
              f"曲线按其余 {len(df) - len(missing)} 条计算")
    out_csv = C.Q3_TABLE_DIR / "t13_fragment_importance.csv"
    detail.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"明细表 -> {out_csv} ({len(detail)} 行)")
    print_stats(detail)
    out_png = fig_fragment(detail, curves)
    print(f"图 -> {out_png}")


if __name__ == "__main__":
    main()
