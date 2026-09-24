"""预测分布展示图（题面四(一)3.(3) 与 4.(4) 的「结果展示」要求）。

一个脚本出两张图，分属两问：
  - 附件3（30 条，**问题2** 任务）→ output/q2/figures/fig_q2_a3_pred_distribution.png
  - 附件4（20 条，**问题3** 任务）→ output/q3/figures/fig_q3_a4_pred_distribution.png

每图两面板：(a) 三分类预测计数（含占比）；(b) 情感强度预测分布（直方图 + 中性零线）。
两张图共用同一分箱（0.5 宽，[-3, 3]）与同一配色，可直接并排对照。

配色约定（仅本图使用）：负向=蓝、中性=灰、正向=红，用于快速识别极性方向。

数据来源（只读运行产物，不重算）：
  - output/q2/t18_final_a3_predictions.csv      附件3 最终推荐口径预测（id/pred_polarity/pred_score）
  - output/q3/q3_predictions_explanations.csv   附件4 预测与解释（取前 3 列）
运行：python code/t26_pred_distribution_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "q2"))
import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

ST.apply()

POLARITY_COLOR: Dict[str, str] = {
    "Negative": ST.COLOR["audio"], "Neutral": ST.COLOR["neutral"], "Positive": ST.COLOR["text"],
}
SCORE_RANGE: Tuple[float, float] = (-3.0, 3.0)
BIN_WIDTH = 0.5
CLASS_ORDER: Tuple[str, ...] = ("Negative", "Neutral", "Positive")


def _bins() -> np.ndarray:
    n = int(round((SCORE_RANGE[1] - SCORE_RANGE[0]) / BIN_WIDTH))
    return np.linspace(SCORE_RANGE[0], SCORE_RANGE[1], n + 1)


def _panel_polarity(ax, df: pd.DataFrame) -> None:
    counts = [int((df["pred_polarity"] == k).sum()) for k in CLASS_ORDER]
    total = max(sum(counts), 1)
    bars = ax.bar([ST.CLASS_CN[k] for k in CLASS_ORDER], counts,
                  color=[POLARITY_COLOR[k] for k in CLASS_ORDER], width=0.5)
    for rect, v in zip(bars, counts):
        ax.text(rect.get_x() + rect.get_width() / 2, v + total * 0.02,
                f"{v}\n({v / total:.0%})", ha="center", fontsize=ST.NOTE_FONT_SIZE)
    ax.set_ylabel("样本数")
    ax.set_ylim(0, max(counts) * 1.28)
    ST.panel_label(ax, f"(a) 预测极性分布（n={total}）")
    ST.style_axes(ax)


def _panel_score(ax, df: pd.DataFrame) -> None:
    scores = df["pred_score"].astype(float).to_numpy()
    ax.hist(scores, bins=_bins(), color=ST.COLOR["accent"], edgecolor="white", linewidth=0.6)
    ax.axvline(0.0, ls="--", lw=1.0, color=ST.COLOR["neutral"])
    ax.set_xlim(*SCORE_RANGE)
    ax.set_xlabel("预测情感强度")
    ax.set_ylabel("样本数")
    ST.panel_label(ax, "(b) 预测强度分布")
    ST.corner_note(ax, f"均值 {scores.mean():+.2f}｜标准差 {scores.std(ddof=1):.2f}")
    ST.style_axes(ax)


def draw(df: pd.DataFrame, tag: str, out: Path) -> Path:
    """`tag` 形如「附件3（30 条）」，写进图内注释方便论文 caption 对应。"""
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    _panel_polarity(axes[0], df)
    _panel_score(axes[1], df)
    ST.inside_note(axes[0], tag, x=0.02, y=0.95, ha="left", va="top")
    fig.tight_layout()
    return ST.save_png(fig, out)


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    missing = [c for c in ("pred_polarity", "pred_score") if c not in df.columns]
    if missing:
        raise KeyError(f"{path} 缺少列 {missing}")
    return df


def main() -> int:
    jobs: List[Tuple[str, Path, Path]] = [
        ("附件3（30 条）", C.OUT_DIR / "t18_final_a3_predictions.csv",
         C.FIG_DIR / "fig_q2_a3_pred_distribution.png"),
        ("附件4（20 条）", C.Q3_EXPLAIN_CSV,
         C.Q3_FIG_DIR / "fig_q3_a4_pred_distribution.png"),
    ]
    outs: List[Path] = []
    for tag, src, dst in jobs:
        if not src.is_file():
            print(f"缺少输入 {src}，跳过")
            continue
        outs.append(draw(_load(src), tag, dst))
    print("图已生成:")
    for p in outs:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
