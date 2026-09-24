"""Q2 混淆矩阵独立成图（计数 + 行归一化双面板）。

背景：混淆矩阵原先只是 `t24_error_attribution` 三合一图的左上子图，不便单独引用。
本脚本把它独立成图，按类别补上样本数与 F1（对角线即召回，行归一化面板可直接读）。

数据来源（只读运行产物，不重算）：
  - output/q2/tables/t24_confusion_matrix.csv   3×3 混淆矩阵（最终集成，验证集）
  - output/q2/t24_error_attribution.json        每类 P/R/F1 与错误流向汇总

产出：output/q2/figures/fig_q2_confusion_matrix.png
运行：python code/q2/t25_confusion_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402

ST.apply()

CM_CSV = C.TABLE_DIR / "t24_confusion_matrix.csv"
ATTR_JSON = C.OUT_DIR / "t24_error_attribution.json"
OUT_PNG = C.FIG_DIR / "fig_q2_confusion_matrix.png"

ANNOT_STRONG_RATIO = 0.6      # 超过该比例×最大值时，格内标注文字改用白色
COLORBAR_FRACTION = 0.046
COLORBAR_PAD = 0.04
GRID_WHITE = "white"
GRID_WIDTH = 0.8
NOTE_Y = -0.05


def _class_names(cm: pd.DataFrame) -> List[str]:
    return [str(c).replace("true_", "") for c in cm.index]


def _short_labels(names: List[str]) -> List[str]:
    return [ST.CLASS_CN.get(n, n) for n in names]


def _annotate(ax: Axes, mat: np.ndarray, as_ratio: bool, strong: float) -> None:
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = float(mat[i, j])
            txt = f"{val:.1%}" if as_ratio else f"{val:.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=ST.NOTE_FONT_SIZE,
                    color="white" if val > strong else ST.COLOR["ink"])


def _draw_panel(ax: Axes, mat: np.ndarray, tag: str, cbar_label: str, as_ratio: bool,
                labels: List[str], vmax: float) -> None:
    im = ax.imshow(mat, cmap=ST.CMAP_SEQUENTIAL, vmin=0.0, vmax=vmax)
    _annotate(ax, mat, as_ratio, vmax * ANNOT_STRONG_RATIO)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(-0.5, len(labels), 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1.0), minor=True)
    ax.grid(which="minor", color=GRID_WHITE, linewidth=GRID_WIDTH)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ST.panel_label(ax, tag)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.figure.colorbar(im, ax=ax, fraction=COLORBAR_FRACTION, pad=COLORBAR_PAD, label=cbar_label)


def _summary_note(flow: Dict[str, Any], counts: np.ndarray) -> str:
    n = int(flow["n"])
    acc = float(np.trace(counts) / n) if n else float("nan")
    per_class = {r["class"]: r["f1"] for r in flow["per_class"]}
    f1_txt = " / ".join(f"{ST.CLASS_CN.get(k, k)} {v:.3f}" for k, v in per_class.items())
    return (f"验证集 n = {n}｜整体 Accuracy = {acc:.3f}｜各类 F1：{f1_txt}｜"
            f"错误中相邻档占 {flow['adjacent_share_of_errors']:.0%}、"
            f"跨档占 {flow['cross_share_of_errors']:.0%}")


def main() -> int:
    if not CM_CSV.is_file() or not ATTR_JSON.is_file():
        print(f"缺少输入：{CM_CSV} 或 {ATTR_JSON}（先跑 t24_error_attribution.py）")
        return 1
    cm = pd.read_csv(CM_CSV, index_col=0)
    attr: Dict[str, Any] = json.loads(ATTR_JSON.read_text(encoding="utf-8"))
    flow = attr["error_flow"]

    counts = cm.to_numpy(dtype=float)
    rows_sum = counts.sum(axis=1, keepdims=True)
    normed = np.divide(counts, rows_sum, out=np.zeros_like(counts), where=rows_sum > 0)
    labels = _short_labels(_class_names(cm))

    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))
    _draw_panel(axes[0], counts, "(a) 混淆矩阵（样本数）", "样本数", False,
                labels, float(counts.max()))
    _draw_panel(axes[1], normed, "(b) 行归一化（对角线＝召回率）", "行内占比", True,
                labels, 1.0)

    fig.text(0.5, NOTE_Y, _summary_note(flow, counts), ha="center",
             fontsize=ST.NOTE_FONT_SIZE, color=ST.COLOR["ink"])
    fig.tight_layout()
    out = ST.save_png(fig, OUT_PNG)
    print(f"图已生成: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
