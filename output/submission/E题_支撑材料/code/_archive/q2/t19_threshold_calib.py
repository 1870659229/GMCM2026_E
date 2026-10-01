"""Q2-T19 决策阈值标定（赛题明文允许"在验证集上选择模型结构、超参数与决策阈值"）。

目的：t17 实验显示种子集成能把 Acc 推到 0.6621，但分类仍是**概率 argmax**（等价于固定
三条概率边界）。本脚本在验证集上搜索两条类间阈值，看能否在不训练的前提下再抬 Acc。

两类规则（都只调 2 个参数，避免过拟合）：
  A. 概率规则：p_pos > t_hi → Positive；p_neg > t_lo → Negative；否则 Neutral
  B. 回归规则：ŷ > τ_hi → Positive；ŷ < τ_lo → Negative；否则 Neutral

**诚实评估（关键）**：直接在全量验证集上搜阈值再报同一批样本的 Acc 是自欺（乐观偏置）。
本脚本用 **K 折 out-of-fold**：在 4/5 折上选阈值，在留出的 1/5 上评估，汇总得到
"样本外标定 Acc"——这是该策略真实可指望的增益。同时给出全量搜索的 in-sample 值作上界参考。

产出：output/q2/t19_threshold_calib.json + tables/t19_threshold_calib.csv
运行：GMCM_T19_VARIANT=selfmm python code/q2/t19_threshold_calib.py
      （默认用 t17 结果目录中全部 selfmm 种子的种子集成）
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t19_thresh")

ROOT = Path(os.environ.get("GMCM_T17_OUT", str(C.OUT_DIR / "t17_results")))
VARIANT = os.environ.get("GMCM_T19_VARIANT", "selfmm")
N_FOLDS = 5
SEED = 42
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)   # 概率网格
REG_GRID = np.round(np.arange(-2.0, 2.01, 0.1), 2)  # 回归网格


def load_ensemble(variant: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取某变体全部种子的预测并做种子集成（平均软概率与回归值）。"""
    runs = sorted(ROOT.glob(f"{variant}_s*/valid_pred.npz"))
    if not runs:
        raise FileNotFoundError(f"{ROOT} 下找不到 {variant}_s*/valid_pred.npz")
    preds = [dict(np.load(p)) for p in runs]
    prob = np.mean([p["cls_prob"] for p in preds], axis=0)
    reg = np.mean([p["reg"] for p in preds], axis=0)
    logger.info("变体 %s：%d 个种子", variant, len(preds))
    return prob, reg, preds[0]["cls_true"], preds[0]["reg_true"]


def acc_of(cls_pred: np.ndarray, cls_true: np.ndarray) -> float:
    return float((cls_pred == cls_true).mean())


def apply_prob_rule(prob: np.ndarray, t_hi: float, t_lo: float) -> np.ndarray:
    """概率规则：先用 p_pos/p_neg 判两端，否则判中性（边界同值取极性，与标签定义一致）。"""
    out = np.full(len(prob), 1, dtype=np.int64)          # 默认 Neutral
    out[prob[:, 2] > t_hi] = 2                           # Positive
    out[prob[:, 0] > t_lo] = 0                           # Negative（后判覆盖，二者互斥性由阈值保证）
    conflict = (prob[:, 2] > t_hi) & (prob[:, 0] > t_lo)
    if conflict.any():                                   # 冲突样本退回 argmax，避免规则退化
        out[conflict] = prob[conflict].argmax(axis=1)
    return out


def apply_reg_rule(reg: np.ndarray, t_hi: float, t_lo: float) -> np.ndarray:
    out = np.full(len(reg), 1, dtype=np.int64)
    out[reg > t_hi] = 2
    out[reg < t_lo] = 0
    return out


def search_prob(prob: np.ndarray, cls_true: np.ndarray) -> Tuple[float, float, float]:
    best = (0.5, 0.5, -1.0)
    for t_hi in GRID:
        for t_lo in GRID:
            a = acc_of(apply_prob_rule(prob, t_hi, t_lo), cls_true)
            if a > best[2]:
                best = (float(t_hi), float(t_lo), a)
    return best


def search_reg(reg: np.ndarray, cls_true: np.ndarray) -> Tuple[float, float, float]:
    best = (0.0, 0.0, -1.0)
    for t_hi in REG_GRID:
        for t_lo in REG_GRID:
            if t_lo > t_hi:
                continue
            a = acc_of(apply_reg_rule(reg, t_hi, t_lo), cls_true)
            if a > best[2]:
                best = (float(t_hi), float(t_lo), a)
    return best


def oof_eval(apply_fn, search_fn, x: np.ndarray, cls_true: np.ndarray,
             k: int, rng: np.random.Generator) -> Tuple[float, List[Tuple[float, float]]]:
    """K 折 out-of-fold：在 k-1 折上选阈值，在留出折上评估。"""
    n = len(cls_true)
    order = rng.permutation(n)
    folds = np.array_split(order, k)
    pred = np.empty(n, dtype=np.int64)
    params: List[Tuple[float, float]] = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        t1, t2, _ = search_fn(x[train_idx], cls_true[train_idx])
        params.append((t1, t2))
        pred[test_idx] = apply_fn(x[test_idx], t1, t2)
    return acc_of(pred, cls_true), params


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        prob, reg, cls_true, _reg_true = load_ensemble(VARIANT)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    n = len(cls_true)
    rng = np.random.default_rng(SEED)

    base_acc = acc_of(prob.argmax(axis=1), cls_true)
    reg_argmax_acc = acc_of(np.digitize(reg, [-C.ZERO_ATOL]) - 1, cls_true)  # 参考：纯回归符号
    rows: List[Dict[str, object]] = [{"strategy": "argmax(prob)", "acc": round(base_acc, 4),
                                      "kind": "baseline", "t_hi": None, "t_lo": None}]

    # 概率规则
    t_hi, t_lo, in_acc = search_prob(prob, cls_true)
    oof_acc, params = oof_eval(apply_prob_rule, search_prob, prob, cls_true, N_FOLDS, rng)
    rows.append({"strategy": "prob-threshold", "acc": round(oof_acc, 4), "kind": "out-of-fold",
                 "t_hi": t_hi, "t_lo": t_lo})
    rows.append({"strategy": "prob-threshold", "acc": round(in_acc, 4), "kind": "in-sample(上界参考)",
                 "t_hi": t_hi, "t_lo": t_lo})
    logger.info("概率规则：out-of-fold Acc=%.4f（全量 in-sample %.4f，基线 %.4f）；折内阈值 %s",
                oof_acc, in_acc, base_acc, params)

    # 回归规则
    r_hi, r_lo, r_in = search_reg(reg, cls_true)
    r_oof, r_params = oof_eval(apply_reg_rule, search_reg, reg, cls_true, N_FOLDS, rng)
    rows.append({"strategy": "reg-threshold", "acc": round(r_oof, 4), "kind": "out-of-fold",
                 "t_hi": r_hi, "t_lo": r_lo})
    rows.append({"strategy": "reg-threshold", "acc": round(r_in, 4), "kind": "in-sample(上界参考)",
                 "t_hi": r_hi, "t_lo": r_lo})
    logger.info("回归规则：out-of-fold Acc=%.4f（全量 in-sample %.4f）；折内阈值 %s",
                r_oof, r_in, r_params)

    df = pd.DataFrame(rows)
    df.to_csv(C.TABLE_DIR / "t19_threshold_calib.csv", index=False, encoding="utf-8-sig")
    out = {
        "variant": VARIANT, "root": str(ROOT), "n_valid": n, "n_folds": N_FOLDS,
        "baseline_argmax_acc": round(base_acc, 4),
        "prob_threshold": {"oof_acc": round(oof_acc, 4), "in_sample_acc": round(in_acc, 4),
                           "full_set_thresholds": [t_hi, t_lo], "fold_thresholds": params},
        "reg_threshold": {"oof_acc": round(r_oof, 4), "in_sample_acc": round(r_in, 4),
                          "full_set_thresholds": [r_hi, r_lo], "fold_thresholds": r_params},
        "note": "out-of-fold 为该策略的真实可指望增益；in-sample 仅作上界参考，不可作为主结果",
    }
    (C.OUT_DIR / "t19_threshold_calib.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("\n%s", df.to_string(index=False))
    logger.info("产出 → %s", C.OUT_DIR / "t19_threshold_calib.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
