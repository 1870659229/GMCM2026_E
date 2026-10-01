"""Q2-T17 显著性检验：种子集成结果与 base 的配对 bootstrap（本机运行）。

动机：t17 的 6 种子集成中，selfmm 的 Acc 达 0.6621，高于 base 的 0.6374（+2.5 pp）。
但 728 条验证集上 1 条样本 = 0.137 pp，且每个变体只有**一次**集成实现，故必须回答：
这个差异是"验证集抽样波动"还是"真优势"？

方法（配对 bootstrap，对**样本维**重采样）：
  对每个变体，取其 6 种子集成的 cls_prob / reg 与 base 的 6 种子集成逐样本配对；
  有放回重采样 N 次（默认 2000），每次计算两者 Acc/Corr 的差值 → 得到差值的经验分布与 95% CI。
  同一重采样索引同时用于两者，保证配对（消除样本难度差异）。

局限（须在报告中如实说明）：
  - 只覆盖"验证集抽样"不确定性，未覆盖"种子抽样"不确定性
    （每个变体仅 6 个种子、且种子集合相同，无法估计种子维方差）；
  - 因此 CI 偏窄，判读时应结合种子间标准差（t17_variant_stats.csv）一起看。

产出：output/q2/t17_results/t17_significance.csv + 控制台表格
运行：python code/q2/t17_significance.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t17_sig")

ROOT = C.T17_SIG_OUT_DIR        # 6 种子档（可用 GMCM_T17_SIG_OUT 覆盖；见 config.py）
N_BOOT = 2000
SEED = 42
VARIANTS = ("base", "selfmm", "dlfr", "selfmm_dlfr")
REF = "base"


def load_seeds() -> Dict[str, List[Dict[str, np.ndarray]]]:
    """读取各变体的逐种子预测。"""
    out: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for v in VARIANTS:
        runs = sorted(ROOT.glob(f"{v}_s*/valid_pred.npz"))
        if runs:
            out[v] = [dict(np.load(p)) for p in runs]
    return out


def ensemble(preds: List[Dict[str, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    """跨种子平均软概率与回归值。"""
    prob = np.mean([p["cls_prob"] for p in preds], axis=0)
    reg = np.mean([p["reg"] for p in preds], axis=0)
    return prob, reg


def delta_metrics(prob_a: np.ndarray, reg_a: np.ndarray, prob_b: np.ndarray,
                  reg_b: np.ndarray, idx: np.ndarray) -> Tuple[float, float]:
    """在给定样本索引上计算 Acc 差与 Corr 差（a − b）。"""
    cls_t = TRUE_CLS[idx]
    reg_t = TRUE_REG[idx]
    acc_a = float((prob_a[idx].argmax(1) == cls_t).mean())
    acc_b = float((prob_b[idx].argmax(1) == cls_t).mean())
    corr_a = float(np.corrcoef(reg_a[idx], reg_t)[0, 1])
    corr_b = float(np.corrcoef(reg_b[idx], reg_t)[0, 1])
    return acc_a - acc_b, corr_a - corr_b


def main() -> int:
    global TRUE_CLS, TRUE_REG
    if not ROOT.is_dir():
        logger.error("目录不存在：%s", ROOT)
        return 1
    seeds = load_seeds()
    if REF not in seeds:
        logger.error("缺少参照变体 %s 的预测", REF)
        return 1
    first = seeds[REF][0]
    TRUE_CLS = first["cls_true"]       # noqa: F841
    TRUE_REG = first["reg_true"]       # noqa: F841
    n = len(TRUE_CLS)
    prob_base, reg_base = ensemble(seeds[REF])
    logger.info("参照 %s：%d 种子集成；验证集 n=%d", REF, len(seeds[REF]), n)

    rng = np.random.default_rng(SEED)
    rows: List[Dict[str, float]] = []
    for v in VARIANTS:
        if v == REF or v not in seeds:
            continue
        pv, rv = ensemble(seeds[v])
        d_acc, d_corr = delta_metrics(pv, rv, prob_base, reg_base, np.arange(n))
        boot_acc, boot_corr = [], []
        for _ in range(N_BOOT):
            idx = rng.integers(0, n, n)
            a, c = delta_metrics(pv, rv, prob_base, reg_base, idx)
            boot_acc.append(a)
            boot_corr.append(c)
        boot_acc = np.asarray(boot_acc)
        boot_corr = np.asarray(boot_corr)
        rows.append({
            "variant": v, "n_seeds": len(seeds[v]),
            "acc_delta": round(d_acc, 4),
            "acc_ci_low": round(float(np.percentile(boot_acc, 2.5)), 4),
            "acc_ci_high": round(float(np.percentile(boot_acc, 97.5)), 4),
            "acc_p_gt0": round(float((boot_acc > 0).mean()), 4),
            "corr_delta": round(d_corr, 4),
            "corr_ci_low": round(float(np.percentile(boot_corr, 2.5)), 4),
            "corr_ci_high": round(float(np.percentile(boot_corr, 97.5)), 4),
            "corr_p_gt0": round(float((boot_corr > 0).mean()), 4),
        })
        logger.info("%-14s ΔAcc=%+.4f [%+.4f, %+.4f] p(>0)=%.3f | ΔCorr=%+.4f [%+.4f, %+.4f] p(>0)=%.3f",
                    v, d_acc, rows[-1]["acc_ci_low"], rows[-1]["acc_ci_high"], rows[-1]["acc_p_gt0"],
                    d_corr, rows[-1]["corr_ci_low"], rows[-1]["corr_ci_high"], rows[-1]["corr_p_gt0"])

    import csv
    out_csv = ROOT / "t17_significance.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (ROOT / "t17_significance.json").write_text(
        json.dumps({"n_boot": N_BOOT, "seed": SEED, "ref": REF, "n_valid": int(n),
                    "caveat": "仅覆盖验证集抽样不确定性，未覆盖种子抽样不确定性",
                    "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("产出 → %s", out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
