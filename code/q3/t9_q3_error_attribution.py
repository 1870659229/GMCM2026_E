"""Q3-T9 可解释模型的验证集错误归因（题面四(一)4.(5) 明文要求）。

**为什么单独一个脚本**：题面要求问题3 章节给出「验证集上的基础性能评价、可视化分析与
错误归因结论」。已有的 `t24_error_attribution.py` 针对的是 **Q2 最终集成**
（`t18_final_valid_pred.npz`）；本脚本针对 **Q3 归因主干 `mat_q3_noaug`**
（不做缺失增强的完整输入主干）重做同口径分析，使 Q3 章节自带闭环证据，
并便于与 Q2 章节横向对照。

口径与依赖：
  - 数据：附件2 `aligned_50` 验证集 728 条（与 Q2/Q3 训练、专项测试全程同版本）
  - 权重：`output/q3/mat_q3_noaug.pt`
  - 归因维度与 t24 完全一致（直接复用其函数），保证两问结论可对照

产出：output/q3/tables/t9_q3_confusion_matrix.csv
      output/q3/tables/t9_q3_error_attribution.csv
      output/q3/tables/t9_q3_typical_errors.csv
      output/q3/q3_error_attribution.json
      output/q3/figures/fig_q3_error_attribution.png
运行：python code/q3/t9_q3_error_attribution.py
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
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import config as C  # noqa: E402
import academic_style as ST  # noqa: E402
import t3_smoke as S  # noqa: E402
import t24_error_attribution as A24  # noqa: E402
import t2_attribution as ATTR  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("q3_attr")

OUT_JSON = C.Q3_OUT_DIR / "q3_error_attribution.json"
CM_CSV = C.Q3_TABLE_DIR / "t9_q3_confusion_matrix.csv"
STRATA_CSV = C.Q3_TABLE_DIR / "t9_q3_error_attribution.csv"
TYPICAL_CSV = C.Q3_TABLE_DIR / "t9_q3_typical_errors.csv"
FIG = C.Q3_FIG_DIR / "fig_q3_error_attribution.png"

ABS_Y_LABELS = ("0–0.5", "0.5–1", "1–2", "2–3")
NULL_LINE = 0.0


def predict_probs(model: Any, feats: Dict[str, np.ndarray],
                  masks: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """一次前向同时取回归预测与三分类概率。

    `t3_smoke.predict` 只返回 argmax（无置信度），而典型错误清单需要置信度，
    故此处直接取 logits 后自行 softmax。
    """
    model.eval()
    regs: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    n = int(feats["text"].shape[0])
    with torch.no_grad():
        for i in range(0, n, C.BATCH_SIZE):
            b = np.arange(i, min(i + C.BATCH_SIZE, n))
            f, mk = S.batch_tensors(feats, masks, b)
            out = model(f, mk)
            regs.append(out["reg"].detach().cpu().numpy())
            probs.append(torch.softmax(out["cls"], dim=-1).detach().cpu().numpy())
    return np.concatenate(regs), np.concatenate(probs)


def make_figure(cm_df: pd.DataFrame, strata: pd.DataFrame, flow: Dict[str, Any]) -> Path:
    """两面板：(a) 混淆矩阵（行归一化，对角线＝召回率）；(b) 真实强度分层的错误率。"""
    ST.apply()
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))

    ax = axes[0]
    mat = cm_df.to_numpy(dtype=float)
    rows = mat.sum(axis=1, keepdims=True)
    normed = np.divide(mat, rows, out=np.zeros_like(mat), where=rows > 0)
    im = ax.imshow(normed, cmap=ST.CMAP_SEQUENTIAL, vmin=0.0, vmax=1.0)
    for i in range(normed.shape[0]):
        for j in range(normed.shape[1]):
            ax.text(j, i, f"{normed[i, j]:.0%}\n({int(mat[i, j])})", ha="center", va="center",
                    fontsize=ST.NOTE_FONT_SIZE,
                    color="white" if normed[i, j] > 0.6 else ST.COLOR["ink"])
    # cm_df 的索引形如 true_Negative，需去前缀后映射中文短标签
    # 注意：右侧色标会挤窄本面板，刻度标签只放类别名（各类样本数见同目录 CSV）
    labels = [ST.CLASS_CN.get(str(n).replace("true_", ""), str(n)) for n in cm_df.index]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ST.panel_label(ax, f"(a) 混淆矩阵（行归一化，n={int(rows.sum())}）")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="行内占比")

    ax = axes[1]
    sub = strata[strata["dimension"] == "abs_true_score"].reset_index(drop=True)
    x = np.arange(len(sub))
    bars = ax.bar(x, sub["error_rate"], color=ST.COLOR["accent"], width=ST.BAR_WIDTH)
    for rect, n in zip(bars, sub["n"]):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.008, f"n={int(n)}",
                ha="center", fontsize=ST.NOTE_FONT_SIZE)
    ax.set_xticks(x, ABS_Y_LABELS[:len(sub)])
    ax.set_xlabel("真实情感强度 |y| 区间")
    ax.set_ylabel("分类错误率")
    ax.set_ylim(0, float(sub["error_rate"].max()) * 1.28)
    ST.panel_label(ax, "(b) 分层错误率")
    ST.style_axes(ax)
    # 柱顶之上是空白带，注释放轴内右上角（放轴外会与左面板标签重叠）
    ST.inside_note(ax, f"Spearman(|y|) = {_spearman(flow):+.3f}", x=0.98, y=0.97, va="top")

    fig.tight_layout()
    return ST.save_png(fig, FIG)


def _spearman(flow: Dict[str, Any]) -> float:
    """把 t24 分层相关性里的 |y| 项取出来做面板注释（缺失时返回 0）。"""
    return float(flow.get("spearman_with_is_wrong", {}).get("abs_true_score") or 0.0)


def main() -> int:
    if not C.Q3_NOAUG_CKPT.is_file():
        logger.error("缺少 Q3 主干权重 %s（先跑 code/q3/t1_noaug_trunk.py）", C.Q3_NOAUG_CKPT)
        return 1
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)

    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    va["masks"] = {
        "text": va["text_mask"],
        "audio": np.abs(va["audio"]).max(axis=2) > C.ZERO_ATOL,
        "vision": np.abs(va["vision"]).max(axis=2) > C.ZERO_ATOL,
    }
    model = ATTR.load_trunk(C.Q3_NOAUG_CKPT)
    logger.info("Q3 主干已加载（%s）", C.Q3_NOAUG_CKPT.name)

    reg, cls_prob = predict_probs(model, va, va["masks"])
    cls_pred = cls_prob.argmax(axis=1)

    flow, cm_df = A24.confusion_and_flow(va["cls"], cls_pred)
    strata, corr = A24.stratified_errors(va, cls_pred, reg)
    flow["spearman_with_is_wrong"] = corr["spearman_with_is_wrong"]
    typical = A24.typical_errors(va, cls_prob, cls_pred)

    met = S.compute_metrics(reg, cls_pred, va["reg"], va["cls"])
    cm_df.to_csv(CM_CSV, encoding="utf-8-sig")
    strata.to_csv(STRATA_CSV, index=False, encoding="utf-8-sig")
    typical.to_csv(TYPICAL_CSV, index=False, encoding="utf-8-sig")
    OUT_JSON.write_text(json.dumps({
        "model": "Q3 归因主干 mat_q3_noaug（不做缺失增强）",
        "n_valid": int(len(va["cls"])),
        "overall_metrics": {k: round(v, 4) for k, v in met.items()},
        "error_flow": flow,
        "stratified": corr,
        "typical_errors_top": typical.head(5).to_dict(orient="records"),
        "note": "口径与 t24（Q2 集成归因）一致，便于两问横向对照",
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    logger.info("整体：acc=%.4f 宏F1=%.4f mae=%.4f corr=%.4f｜错误 %d/%d（相邻 %.0f%%、跨档 %.0f%%）",
                met["acc"], met["f1_macro"], met["mae"], met["pearson"], flow["n_wrong"], flow["n"],
                100 * flow["adjacent_share_of_errors"], 100 * flow["cross_share_of_errors"])
    for row in flow["per_class"]:
        logger.info("  %-9s P=%.3f R=%.3f F1=%.3f (n=%d)", row["class"], row["precision"],
                    row["recall"], row["f1"], row["support"])
    logger.info("|y| 与错误的 Spearman = %s", corr["spearman_with_is_wrong"]["abs_true_score"])
    make_figure(cm_df, strata, flow)
    logger.info("产出 → %s / %s / %s / %s / %s", CM_CSV, STRATA_CSV, TYPICAL_CSV, OUT_JSON, FIG)
    return 0


if __name__ == "__main__":
    sys.exit(main())
