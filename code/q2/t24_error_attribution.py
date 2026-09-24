"""Q2-T24 系统性错误归因（赛题第四章 3.(4) 与 4.(5) 明文要求"错误归因结论"）。

赛题要求 Q2 与 Q3 都要给出「验证集上的基础性能评价、可视化分析与**错误归因结论**」。
此前仅有"缺失越重错误越多"一句定性描述。本脚本做四层归因：

  (1) **错误流向**：三分类混淆矩阵 + 每类 P/R/F1；并按标签的**有序性**拆分为
      "相邻档错误"（Neg↔Neu、Neu↔Pos）与"跨档错误"（Neg↔Pos）——后者才是真正的语义失误。
  (2) **分层错误率**：按 类别 / 真实强度 |y| / 文本有效长度 / 音-视可用率 分层，
      给出各层错误率与 MAE，并计算与错误指示变量的相关性（点二列相关）。
  (3) **缺失条件的错误增长**：读取 t5（冻特征）与 t8（联合微调）消融矩阵，
      用 1−Acc 定义错误率，量化其随缺失率的增长（与 t23 的幂律互为印证）。
  (4) **典型错误样本**：最高置信度错误清单（含 id/真值/预测/置信度），供论文举例复核。

模型口径：最终集成模型（`output/q2/t18_final_valid_pred.npz`，由 t18_super_ensemble 产出）。

产出：output/q2/tables/t24_error_attribution.csv、t24_confusion_matrix.csv、
      t24_typical_errors.csv、output/q2/t24_error_attribution.json、
      figures/t24_error_attribution.png（混淆矩阵另见 t25_confusion_figure.py）
运行：python code/q2/t24_error_attribution.py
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
import t3_smoke as S  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t24_attr")

FINAL_NPZ = C.T18_FINAL_NPZ
# 路径统一由 config 提供（本机重跑产物优先、云端回传副本兜底），勿在各脚本里写死
ABLATIONS: Tuple[Tuple[str, Path], ...] = (
    ("frozen_MAT", C.ABLATION_CSV),
    ("mm_finetune", C.first_existing(*C.MM_FT_ABLATION_CANDIDATES)),
)
ABS_Y_BINS = (0.0, 0.5, 1.0, 2.0, 3.01)      # 真实强度分层边界
LEN_QUANTILES = (0.0, 0.33, 0.67, 1.0)         # 文本/音视可用率的分位分层
TOP_ERRORS = 10
MODEL_CN: Dict[str, str] = {"frozen_MAT": "冻特征主干", "mm_finetune": "联合微调"}
MODEL_SHOWN_CONDITIONS: Tuple[str, ...] = ("T", "AV", "TAV")   # 错误增长面板的代表性组合
LEGEND_Y = -0.10                   # 共享图例位置（先 tight_layout 再放图例）


# ---------------------------------------------------------------- (1) 错误流向
def confusion_and_flow(cls_true: np.ndarray, cls_pred: np.ndarray) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """混淆矩阵 + 每类指标 + 相邻/跨档错误分解。"""
    mat = np.zeros((C.N_CLASSES, C.N_CLASSES), dtype=int)
    for t, p in zip(cls_true, cls_pred):
        mat[t, p] += 1
    rows = []
    for c, name in enumerate(C.CLASS_NAMES):
        tp = int(mat[c, c])
        fp = int(mat[:, c].sum() - tp)
        fn = int(mat[c, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"class": name, "support": int(mat[c, :].sum()), "precision": round(prec, 4),
                     "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0})
    wrong = cls_true != cls_pred
    adj = ((np.abs(cls_true.astype(int) - cls_pred.astype(int)) == 1) & wrong).sum()
    far = ((np.abs(cls_true.astype(int) - cls_pred.astype(int)) == 2) & wrong).sum()
    flow = {
        "n": int(len(cls_true)), "n_wrong": int(wrong.sum()),
        "error_rate": round(float(wrong.mean()), 4),
        "adjacent_errors": int(adj), "cross_level_errors": int(far),
        "adjacent_share_of_errors": round(float(adj) / max(int(wrong.sum()), 1), 4),
        "cross_share_of_errors": round(float(far) / max(int(wrong.sum()), 1), 4),
        "per_class": rows,
        "confusion_matrix": mat.tolist(),
    }
    cm_df = pd.DataFrame(mat, index=[f"true_{n}" for n in C.CLASS_NAMES],
                         columns=[f"pred_{n}" for n in C.CLASS_NAMES])
    return flow, cm_df


# ---------------------------------------------------------------- (2) 分层错误率
def stratified_errors(va: Dict[str, np.ndarray], cls_pred: np.ndarray,
                      reg_pred: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """按四个维度分层统计错误率与 MAE，并给出与错误指示变量的相关性。"""
    wrong = (cls_pred != va["cls"]).astype(float)
    abs_err = np.abs(reg_pred - va["reg"])
    text_len = va["text_mask"].sum(axis=1).astype(float)
    a_avail = va["masks"]["audio"].mean(axis=1).astype(float)
    v_avail = va["masks"]["vision"].mean(axis=1).astype(float)
    features: Dict[str, np.ndarray] = {
        "abs_true_score": np.abs(va["reg"]),
        "text_valid_len": text_len,
        "audio_avail_rate": a_avail,
        "vision_avail_rate": v_avail,
    }
    rows: List[Dict[str, Any]] = []
    for name, x in features.items():
        if name == "abs_true_score":
            bins = np.digitize(x, ABS_Y_BINS) - 1
            labels = [f"|y|∈({ABS_Y_BINS[i]:.1f},{ABS_Y_BINS[i+1]:.1f}]"
                      for i in range(len(ABS_Y_BINS) - 1)]
        else:
            edges = np.quantile(x, LEN_QUANTILES)
            edges[0], edges[-1] = -np.inf, np.inf
            bins = np.digitize(x, edges[1:-1])
            labels = [f"Q{i+1}({edges[i]:.2f}~{edges[i+1]:.2f})" for i in range(len(edges) - 1)]
        for b, lab in enumerate(labels):
            sel = bins == b
            if sel.sum() == 0:
                continue
            rows.append({"dimension": name, "stratum": lab, "n": int(sel.sum()),
                         "error_rate": round(float(wrong[sel].mean()), 4),
                         "mae": round(float(abs_err[sel].mean()), 4)})
    # 相关性：错误指示（0/1）与连续特征的秩相关（Spearman 对二值变量仍可用）
    corr: Dict[str, Any] = {}
    for name, x in features.items():
        r = pd.Series(x).corr(pd.Series(wrong), method="spearman")
        corr[name] = round(float(r), 4) if np.isfinite(r) else None
    # 类别维度的错误率
    for c, name in enumerate(C.CLASS_NAMES):
        sel = va["cls"] == c
        rows.append({"dimension": "true_class", "stratum": name, "n": int(sel.sum()),
                     "error_rate": round(float(wrong[sel].mean()), 4),
                     "mae": round(float(abs_err[sel].mean()), 4)})
    return pd.DataFrame(rows), {"spearman_with_is_wrong": corr}


# ---------------------------------------------------------------- (3) 缺失条件的错误增长
def error_growth() -> List[Dict[str, Any]]:
    """由消融矩阵计算错误率（1−Acc）随缺失率的增长情况。"""
    out: List[Dict[str, Any]] = []
    for name, path in ABLATIONS:
        if not path.is_file():
            logger.warning("[%s] 缺少消融矩阵 %s → 该模型的错误增长分析被跳过，"
                           "对应面板会少一条曲线。请在本机重跑 t8 生成 %s，"
                           "或保留云端回传副本 %s",
                           name, path, C.MM_FT_ABLATION_CSV,
                           C.MM_FT_ABLATION_CANDIDATES[-1])
            continue
        df = pd.read_csv(path)
        base = float(df[df["dim"] == "baseline"]["acc"].iloc[0])
        tra = df[df["dim"] == "type_x_ratio"]
        for cond in sorted(tra["condition"].unique()):
            sub = tra[tra["condition"] == cond].sort_values("ratio")
            r = sub["ratio"].to_numpy(float)
            err = 1.0 - sub["acc"].to_numpy(float)
            # 线性斜率（每 10% 缺失带来的错误率增量）作为简洁量化指标
            slope = float(np.polyfit(r, err, 1)[0]) if len(r) >= 2 else float("nan")
            out.append({"model": name, "condition": cond, "base_error": round(1 - base, 4),
                        "max_error": round(float(err.max()), 4),
                        "err_increase_at_0.7": round(float(err[-1] - (1 - base)), 4),
                        "slope_per_10pct": round(slope * 0.1, 4)})
    return out


# ---------------------------------------------------------------- (4) 典型错误样本
def typical_errors(va: Dict[str, np.ndarray], cls_prob: np.ndarray,
                   cls_pred: np.ndarray) -> pd.DataFrame:
    """按"置信度最高却错"排序，取前 N 条供复核。"""
    conf = cls_prob.max(axis=1)
    wrong = cls_pred != va["cls"]
    idx = np.argsort(-np.where(wrong, conf, -1.0))[:TOP_ERRORS]
    return pd.DataFrame({
        "id": [str(va["ids"][i]) for i in idx],
        "true_polarity": [C.CLASS_NAMES[c] for c in va["cls"][idx]],
        "pred_polarity": [C.CLASS_NAMES[c] for c in cls_pred[idx]],
        "confidence": np.round(conf[idx], 4),
        "true_score": np.round(va["reg"][idx], 3),
        "text_valid_len": va["text_mask"][idx].sum(axis=1),
        "audio_avail": np.round(va["masks"]["audio"][idx].mean(axis=1), 3),
        "vision_avail": np.round(va["masks"]["vision"][idx].mean(axis=1), 3),
    })


def _compact_stratum(label: str) -> str:
    """把 `|y|∈(0.0,0.5]` 压成紧凑区间 `0–0.5`，分位标签原样保留。

    横排 4 个短标签不会与 y 刻度或彼此重叠，无需旋转。
    """
    s = str(label).replace("|y|∈", "")
    s = s.replace("(0.0,", "0–").replace("(0.5,", "0.5–").replace("(1.0,", "1–")
    s = s.replace("(2.0,", "2–").replace(",3.01]", "").replace("(", "").replace("]", "")
    return s


def make_figure(strata: pd.DataFrame, growth: List[Dict[str, Any]]) -> None:
    """两个面板：分层错误率、缺失导致的错误增长。

    混淆矩阵已独立为 `t25_confusion_figure.py`，此处不再重复呈现。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ST.apply()
    fig, axes = plt.subplots(1, 2, figsize=ST.strip(2))

    ax = axes[0]
    series_label = {"abs_true_score": "真实强度 |y|", "text_valid_len": "文本有效长度"}
    for idx, dim in enumerate(("abs_true_score", "text_valid_len")):
        sub = strata[strata["dimension"] == dim]
        if sub.empty:
            continue
        sty = ST.series_style(idx)
        ax.plot(range(len(sub)), sub["error_rate"],
                marker=sty["marker"], ls=sty["linestyle"], color=sty["color"],
                ms=ST.MARKER_SIZE, lw=ST.LINE_WIDTH)
    sub_abs = strata[strata["dimension"] == "abs_true_score"].reset_index(drop=True)
    ax.set_xticks(range(len(sub_abs)))
    ax.set_xticklabels([_compact_stratum(v) for v in sub_abs["stratum"]])
    ax.set_xlabel("真实情感强度 |y| 区间")
    ax.set_ylabel("错误率")
    ST.panel_label(ax, "(a) 分层错误率")
    ST.style_axes(ax)

    # 6 个双行长标签在版心宽下会互相挤压 → 改用横向条形，标签移到 y 轴
    ax = axes[1]
    labels, values, colors = [], [], []
    for model in sorted({g["model"] for g in growth}):
        for cond in MODEL_SHOWN_CONDITIONS:
            hit = next((g for g in growth
                        if g["model"] == model and g["condition"] == cond), None)
            if hit is None:
                continue
            labels.append(f"{MODEL_CN.get(model, model)}·{ST.COMBO_CN.get(cond, cond)}")
            values.append(hit["err_increase_at_0.7"])
            colors.append(ST.COMBO_COLOR.get(cond, ST.COLOR["neutral"]))
    ypos = np.arange(len(labels))
    ax.barh(ypos, values, color=colors, height=0.6)
    ax.set_yticks(ypos, labels)
    ax.invert_yaxis()
    ax.set_xlabel("错误率增量（r = 70%）")
    ST.panel_label(ax, "(b) 缺失导致的错误增长")
    ST.style_axes(ax, grid_axis="x")

    handles = [ST.proxy(ST.series_style(i)["color"], ST.series_style(i)["linestyle"],
                        ST.series_style(i)["marker"], lab)
               for i, lab in enumerate(series_label.values())]
    handles += [ST.proxy(ST.COMBO_COLOR[c], "none", "s", ST.COMBO_CN[c])
                for c in MODEL_SHOWN_CONDITIONS]
    fig.tight_layout()
    ST.legend_below(fig, handles, [h.get_label() for h in handles], ncol=5, y=LEGEND_Y)

    out = C.FIG_DIR / "t24_error_attribution.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ST.save_png(fig, out)
    logger.info("图 → %s", out)


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if not FINAL_NPZ.is_file():
        logger.error("缺少最终集成预测 %s（先跑 t18_super_ensemble.py）", FINAL_NPZ)
        return 1
    d = dict(np.load(FINAL_NPZ))
    cls_true, reg_true = d["cls_true"], d["reg_true"]
    cls_pred = d["cls_prob"].argmax(axis=1)

    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    va["masks"] = {"text": va["text_mask"],
                   "audio": np.abs(va["audio"]).max(axis=2) > C.ZERO_ATOL,
                   "vision": np.abs(va["vision"]).max(axis=2) > C.ZERO_ATOL}

    flow, cm_df = confusion_and_flow(cls_true, cls_pred)
    strata, corr = stratified_errors(va, cls_pred, d["reg"])
    growth = error_growth()
    typ = typical_errors(va, d["cls_prob"], cls_pred)

    cm_df.to_csv(C.TABLE_DIR / "t24_confusion_matrix.csv", encoding="utf-8-sig")
    strata.to_csv(C.TABLE_DIR / "t24_error_attribution.csv", index=False, encoding="utf-8-sig")
    typ.to_csv(C.TABLE_DIR / "t24_typical_errors.csv", index=False, encoding="utf-8-sig")

    met = S.compute_metrics(d["reg"], cls_pred, reg_true, cls_true)
    logger.info("整体：acc=%.4f 宏F1=%.4f mae=%.4f corr=%.4f | 错误 %d/%d（相邻 %.0f%%、跨档 %.0f%%）",
                met["acc"], met["f1_macro"], met["mae"], met["pearson"], flow["n_wrong"], flow["n"],
                100 * flow["adjacent_share_of_errors"], 100 * flow["cross_share_of_errors"])
    for row in flow["per_class"]:
        logger.info("  %-9s P=%.3f R=%.3f F1=%.3f (n=%d)", row["class"], row["precision"],
                    row["recall"], row["f1"], row["support"])
    logger.info("错误率 Spearman 相关：%s", corr["spearman_with_is_wrong"])
    if growth:
        worst = max(growth, key=lambda g: g["err_increase_at_0.7"])
        logger.info("缺失导致错误增长最大：%s/%s +%.4f（r=70%%）", worst["model"],
                    worst["condition"], worst["err_increase_at_0.7"])

    (C.OUT_DIR / "t24_error_attribution.json").write_text(json.dumps({
        "model": "t18_super_ensemble (t14_plus_selfmm)",
        "overall_metrics": {k: round(v, 4) for k, v in met.items()},
        "error_flow": flow, "stratified": corr,
        "error_growth_by_missing": growth,
        "typical_errors_top": typ.head(5).to_dict(orient="records"),
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    make_figure(strata, growth)
    logger.info("产出 → %s / %s / %s", C.TABLE_DIR / "t24_error_attribution.csv",
                C.TABLE_DIR / "t24_confusion_matrix.csv", C.TABLE_DIR / "t24_typical_errors.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
