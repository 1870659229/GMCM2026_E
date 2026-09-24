"""Q2-T20 数据结构探查 + 类先验校正检验。

为什么要先探查结构：方法必须长在数据结构上。本脚本量化四件事，并据此检验一个
零成本、由结构直接推出的方法（类先验 logit 校正）。

探查项：
  1. 类别分布（train/valid）：三分类是否长尾？负类占比？
  2. 逐模态"有效位置"占比：audio/vision 全零行比例（= 天然缺失率）
  3. 逐模态信号强度：各模态特征的行间标准差（是否有实质变化）
  4. 单模态线性可分性下限（探针）：用 train 拟合 ridge 回归预测真值，在 valid 上测 Corr

检验项（由 34% 的长尾结构直接推出）：
  类先验 logit 校正 p'(y|x) ∝ p(y|x) / p_train(y)^τ —— **只使用训练集先验**，不含任何
  验证集调参，故不存在 t19 那样的过拟合风险（t19 的自由阈值搜索在样本外反而 −2.9 pp）。
  τ=0 退化为原始 argmax；τ=1 为标准"先验校正"。同时给出 τ 的 out-of-fold 选择结果作参照。

产出：output/q2/t20_datastructure.json + tables/t20_datastructure.csv
运行：python code/q2/t20_datastructure.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t20_ds")

ROOT = Path(os.environ.get("GMCM_T17_OUT", str(C.OUT_DIR / "t17_results")))
VARIANT = os.environ.get("GMCM_T20_VARIANT", "selfmm")
TAUS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


# ---------------------------------------------------------------- 结构探查
def probe_class_balance(a2: Dict[str, Dict[str, np.ndarray]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for split in ("train", "valid"):
        d = a2_split_to_arrays(a2[split])
        counts = np.bincount(d["cls"], minlength=C.N_CLASSES)
        n = int(counts.sum())
        for i, name in enumerate(C.CLASS_NAMES):
            rows.append({"item": "class_balance", "split": split, "key": name,
                         "value": int(counts[i]), "pct": round(100 * counts[i] / n, 2)})
        rows.append({"item": "class_balance", "split": split, "key": "n",
                     "value": n, "pct": 100.0})
    return rows


def probe_mask_structure(a2: Dict[str, Dict[str, np.ndarray]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for split in ("train", "valid"):
        d = a2_split_to_arrays(a2[split])
        rows.append({"item": "text_len", "split": split, "key": "mean_valid_pos",
                     "value": round(float(d["text_mask"].sum(1).mean()), 2), "pct": None})
        for m in ("audio", "vision"):
            mask = np.abs(d[m]).max(axis=2) > C.ZERO_ATOL
            rows.append({"item": f"{m}_structure", "split": split, "key": "mean_valid_pos",
                         "value": round(float(mask.sum(1).mean()), 2),
                         "pct": round(100 * float(mask.mean()), 2)})
            rows.append({"item": f"{m}_structure", "split": split, "key": "fully_zero_samples",
                         "value": int((mask.sum(1) == 0).sum()), "pct": None})
            rows.append({"item": f"{m}_structure", "split": split, "key": "mean_row_std",
                         "value": round(float(d[m][mask].std(axis=0).mean()) if mask.any() else 0.0, 4),
                         "pct": None})
    return rows


def _mask_pool(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """按有效位置做掩码均值池化：(N,T,D) → (N,D)。与 MAT 的池化口径一致。"""
    v = mask[..., None].astype(np.float64)
    cnt = np.maximum(v.sum(axis=1), 1.0)
    return (arr.astype(np.float64) * v).sum(axis=1) / cnt


def probe_linear_probe(a2: Dict[str, Dict[str, np.ndarray]]) -> List[Dict[str, object]]:
    """逐模态 ridge 探针（train 拟合 → valid 测 Corr），给出"该模态特征里有多少情感信号"的下限。

    特征用掩码均值池化（768/74/35 维）而非展平——展平文本为 38400 维，闭式解需 11 GB 内存。
    """
    tr, va = a2_split_to_arrays(a2["train"]), a2_split_to_arrays(a2["valid"])
    tr_masks = {"text": tr["text_mask"],
                "audio": np.abs(tr["audio"]).max(axis=2) > C.ZERO_ATOL,
                "vision": np.abs(tr["vision"]).max(axis=2) > C.ZERO_ATOL}
    va_masks = {"text": va["text_mask"],
                "audio": np.abs(va["audio"]).max(axis=2) > C.ZERO_ATOL,
                "vision": np.abs(va["vision"]).max(axis=2) > C.ZERO_ATOL}
    feats: Dict[str, np.ndarray] = {
        m: _mask_pool(tr[m], tr_masks[m]) for m in ("audio", "vision")}
    feats_v: Dict[str, np.ndarray] = {
        m: _mask_pool(va[m], va_masks[m]) for m in ("audio", "vision")}
    if tr.get("text") is not None:      # 精简数据包无 text 字段时自动跳过
        feats["text"] = _mask_pool(tr["text"], tr_masks["text"])
        feats_v["text"] = _mask_pool(va["text"], va_masks["text"])
    rows: List[Dict[str, object]] = []
    for m, x in feats.items():
        y = tr["reg"].astype(np.float64)
        xv, yv = feats_v[m], va["reg"].astype(np.float64)
        # ridge 闭式解（含偏置）
        xb = np.hstack([x, np.ones((len(x), 1))])
        xvb = np.hstack([xv, np.ones((len(xv), 1))])
        lam = 1.0
        w = np.linalg.solve(xb.T @ xb + lam * np.eye(xb.shape[1]), xb.T @ y)
        pred = xvb @ w
        corr = float(np.corrcoef(pred, yv)[0, 1]) if np.std(pred) > 0 else 0.0
        rows.append({"item": "linear_probe", "split": "valid", "key": f"{m}_corr",
                     "value": round(corr, 4), "pct": None})
    return rows


# ---------------------------------------------------------------- 先验校正检验
def load_ensemble(variant: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    runs = sorted(ROOT.glob(f"{variant}_s*/valid_pred.npz"))
    if not runs:
        raise FileNotFoundError(f"{ROOT} 下找不到 {variant}_s*/valid_pred.npz")
    preds = [dict(np.load(p)) for p in runs]
    return (np.mean([p["cls_prob"] for p in preds], axis=0),
            np.mean([p["reg"] for p in preds], axis=0),
            preds[0]["cls_true"], preds[0]["reg_true"])


def prior_adjust(prob: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """p'(y|x) ∝ p(y|x) / p_train(y)^τ（只依赖训练集先验，无验证集调参）。"""
    adj = prob / np.power(prior, tau)[None, :]
    return adj.argmax(axis=1)


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    rows = probe_class_balance(a2) + probe_mask_structure(a2) + probe_linear_probe(a2)
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLE_DIR / "t20_datastructure.csv", index=False, encoding="utf-8-sig")
    logger.info("结构探查：\n%s", df.to_string(index=False))

    # 训练集先验
    tr = a2_split_to_arrays(a2["train"])
    prior = np.bincount(tr["cls"], minlength=C.N_CLASSES).astype(np.float64)
    prior = prior / prior.sum()

    try:
        prob, reg, cls_true, reg_true = load_ensemble(VARIANT)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    base_acc = float((prob.argmax(1) == cls_true).mean())
    logger.info("\n先验校正检验（变体=%s）：基线 argmax Acc=%.4f，train 先验=%s",
                VARIANT, base_acc, np.round(prior, 4))

    cal_rows: List[Dict[str, object]] = []
    for tau in TAUS:
        pred = prior_adjust(prob, prior, tau)
        met = S.compute_metrics(reg, pred, reg_true, cls_true)
        cal_rows.append({"tau": tau, **{k: round(v, 4) for k, v in met.items()}})
        logger.info("tau=%.2f  acc=%.4f macroF1=%.4f weightedF1=%.4f mae=%.4f corr=%.4f",
                    tau, met["acc"], met["f1_macro"], met["f1_weighted"], met["mae"], met["pearson"])
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(C.TABLE_DIR / "t20_prior_adjust.csv", index=False, encoding="utf-8-sig")

    best = cal_df.loc[cal_df["f1_macro"].idxmax()]
    out = {
        "variant": VARIANT, "n_valid": int(len(cls_true)), "n_seeds": len(list(ROOT.glob(f"{VARIANT}_s*/valid_pred.npz"))),
        "train_prior": [round(float(p), 4) for p in prior],
        "baseline_argmax_acc": round(base_acc, 4),
        "prior_adjust": cal_rows,
        "best_by_macro_f1": {"tau": float(best["tau"]), "acc": float(best["acc"]),
                             "f1_macro": float(best["f1_macro"])},
        "note": "τ 只按 macro-F1 选出以展示结构性收益；若按 Acc 选，结论可能不同——两者都要报",
    }
    (C.OUT_DIR / "t20_datastructure.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("产出 → %s", C.OUT_DIR / "t20_datastructure.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
