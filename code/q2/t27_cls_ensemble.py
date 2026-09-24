"""Q2-T27 分类导向集成的**严格验证**：现成收益是否真实，还是验证集搜索的假象？

**为什么需要这个脚本**：
  t18 的推荐口径 `t14_plus_selfmm` 是**为 Corr 选**的（Corr 0.6997，与文献差距最大项），
  但它把回归强、分类弱的 t7 / t17_* 混了进来，**分类指标反而不如单主干 main**：
      main 单独：宏F1 0.6254 / 加权F1 0.6475
      t14_plus_selfmm：宏F1 0.6094 / 加权F1 0.6386   ← 更低
  而 t18 的 Acc 网格上界（0.6593）搜出来的权重恰为 **main 0.5 + t8 0.5**（分类最强两个成员等权）。
  **但那是从 2187 个权重组合里搜出来的，有选择偏差。** 本脚本回答：

      「把口径改成分类导向，收益是真的吗？」

**方法（针对选择偏差设计）**：
  1. **只评估预设组合**，不做任何权重搜索。组合的选择依据**先验声明**：某成员的分类能力
     （宏F1 排名），而不是在验证集上试出来的；
  2. 对关键对比（分类导向 vs 当前推荐）做**配对 bootstrap**（样本维重采样 2000 次），
     给出 Acc / 宏F1 差值的 95% CI——若 CI 跨 0 则差异不可宣称；
  3. 做 **McNemar 精确检验**（同一批样本上的对错翻转），这是分类器成对比较的正确检验；
  4. 明示代价：Corr / MAE 会掉多少。

产出：
  output/q2/t27_cls_ensemble.json          各预设组合指标 + 统计检验
  output/q2/tables/t27_cls_ensemble.csv    对比表
  output/q2/tables/t27_bootstrap_ci.csv    差值的 95% CI
运行：python code/q2/t27_cls_ensemble.py
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402
import t18_super_ensemble as T18  # noqa: E402
from t0_data import load_a3_aligned  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t27_cls_ensemble")

# 预设组合（**不做权重搜索**）。选择依据 = 成员自身的分类能力（t18 单模记录的宏F1 排名）：
#   main 0.6254（第 1）、t8 0.6233（第 2）、t17_selfmm 0.6079、t7 0.6070、t17_dlfr 0.5973 …
PRESETS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "single_main": ("单主干（分类最强单模）", ("main",)),
    "cls_main_t8": ("分类导向：main+t8（宏F1 前二）", ("main", "t8")),
    "cls_main_t8_selfmm": ("分类导向：main+t8+t17_selfmm", ("main", "t8", "t17_selfmm")),
    "reg_t14_three": ("回归导向：main+t7+t8", ("main", "t7", "t8")),
    "reg_recommended": ("当前推荐：main+t7+t8+t17_selfmm", ("main", "t7", "t8", "t17_selfmm")),
}
# 关键对比（分类导向 vs 当前推荐）：需要统计检验给出可信区间
KEY_A, KEY_B = "cls_main_t8", "reg_recommended"
N_BOOT = 2000
BOOT_SEED = 20260924
PRIOR_TAU = 0.25

OUT_JSON = C.OUT_DIR / "t27_cls_ensemble.json"
OUT_CSV = C.TABLE_DIR / "t27_cls_ensemble.csv"
OUT_BOOT = C.TABLE_DIR / "t27_bootstrap_ci.csv"


def f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """宏 F1（bootstrap 里被调用数千次，故直接走 sklearn 单指标接口）。"""
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def mcnemar_exact(ok_a: np.ndarray, ok_b: np.ndarray) -> Tuple[int, int, float]:
    """McNemar 精确检验（双侧）：只统计"一个对一个错"的翻转样本。

    返回 (a错b对 的数量, a对b错 的数量, p 值)。p 由二项分布精确计算，避免 scipy 依赖。
    """
    n01 = int(np.sum(~ok_a & ok_b))
    n10 = int(np.sum(ok_a & ~ok_b))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2 ** n)
    return n01, n10, min(1.0, 2.0 * tail)


def paired_bootstrap(cls_a: np.ndarray, cls_b: np.ndarray, y: np.ndarray,
                     n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """配对 bootstrap：同一批重采样索引同时用于两个组合，估计 Acc/宏F1 差值的 95% CI。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    d_acc: List[float] = []
    d_f1: List[float] = []
    for _ in range(n_boot):
        b = rng.choice(idx, size=idx.size, replace=True)
        ya, yb, yr = cls_a[b], cls_b[b], y[b]
        d_acc.append(float((ya == yr).mean() - (yb == yr).mean()))
        d_f1.append(f1_macro(yr, ya) - f1_macro(yr, yb))
    out: Dict[str, Any] = {}
    for name, arr in (("acc", d_acc), ("f1_macro", d_f1)):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[name] = {"mean_diff_pp": round(float(np.mean(arr)) * 100, 3),
                     "ci95_pp": [round(float(lo) * 100, 3), round(float(hi) * 100, 3)],
                     "p_two_sided": round(float(2 * min((np.array(arr) <= 0).mean(),
                                                        (np.array(arr) >= 0).mean())), 4)}
    return out


def build_members() -> Dict[str, Dict[str, np.ndarray]]:
    """汇总全部成员在验证集上的预测：t17 变体读产物，main/t7/t8 现场推理（复用 t18 口径）。"""
    members: Dict[str, Dict[str, np.ndarray]] = {}
    for v in C.T17_VARIANTS:
        try:
            val, _a3 = T18.load_t17_member(v)
        except FileNotFoundError as e:
            logger.warning("跳过 t17_%s（%s）", v, e)
            continue
        members[f"t17_{v}"] = val

    from transformers import AutoModel
    bert = AutoModel.from_pretrained(str(C.BERT_DIR))
    for name, (val, _a3p) in T18.make_predictors(bert, load_a3_aligned()).items():
        members[name] = val
    return members


def evaluate_presets(members: Dict[str, Dict[str, np.ndarray]], prior: np.ndarray
                     ) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """逐预设组合评估（argmax 与先验校正两种决策都报），返回记录表与各组合的分类预测。"""
    any_val = next(iter(members.values()))
    cls_true, reg_true = any_val["cls_true"], any_val["reg_true"]
    rows: List[Dict[str, Any]] = []
    cls_pred: Dict[str, np.ndarray] = {}
    for key, (desc, names) in PRESETS.items():
        missing = [n for n in names if n not in members]
        if missing:
            logger.warning("跳过 %s：缺成员 %s", key, missing)
            continue
        reg, prob = T18.blend(members, {n: 1.0 for n in names})
        arg = prob.argmax(1)
        adj = (prob / np.power(prior, PRIOR_TAU)[None, :]).argmax(1)
        m_arg = S.compute_metrics(reg, arg, reg_true, cls_true)
        m_adj = S.compute_metrics(reg, adj, reg_true, cls_true)
        cls_pred[key] = arg
        rows.append({
            "combo": key, "desc": desc, "members": "+".join(names), "n_members": len(names),
            "acc": round(m_arg["acc"], 4), "f1_macro": round(m_arg["f1_macro"], 4),
            "f1_weighted": round(m_arg["f1_weighted"], 4),
            "prior_acc": round(m_adj["acc"], 4), "prior_f1_macro": round(m_adj["f1_macro"], 4),
            "prior_f1_weighted": round(m_adj["f1_weighted"], 4),
            "mae": round(m_arg["mae"], 4), "pearson": round(m_arg["pearson"], 4),
        })
        logger.info("[%s] %s → acc=%.4f 宏F1=%.4f 加权F1=%.4f | mae=%.4f corr=%.4f",
                    key, desc, m_arg["acc"], m_arg["f1_macro"], m_arg["f1_weighted"],
                    m_arg["mae"], m_arg["pearson"])
    return rows, cls_pred


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if not C.T17_OUT_DIR.is_dir():
        logger.error("缺少 t17 产物目录 %s（生成命令见 CODE_OUTPUTS_MANIFEST.md §6）", C.T17_OUT_DIR)
        return 1

    members = build_members()
    logger.info("成员齐备：%s", list(members))

    from t0_data import a2_split_to_arrays, load_a2
    tr = a2_split_to_arrays(load_a2()["train"])
    prior = np.bincount(tr["cls"], minlength=C.N_CLASSES).astype(np.float64)
    prior = prior / prior.sum()

    rows, cls_pred = evaluate_presets(members, prior)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    report: Dict[str, Any] = {
        "note": "预设组合（无权重搜索）；选择依据为成员自身分类能力（宏F1 排名），非验证集搜索",
        "n_valid": int(len(next(iter(members.values()))["cls_true"])),
        "n_boot": N_BOOT, "key_comparison": [KEY_A, KEY_B], "combos": rows,
    }

    if KEY_A in cls_pred and KEY_B in cls_pred:
        y = next(iter(members.values()))["cls_true"]
        ok_a, ok_b = cls_pred[KEY_A] == y, cls_pred[KEY_B] == y
        n01, n10, p_mc = mcnemar_exact(ok_a, ok_b)
        bs = paired_bootstrap(cls_pred[KEY_A], cls_pred[KEY_B], y)
        report["stats"] = {
            "comparison": f"{KEY_A} − {KEY_B}（分类导向 − 当前推荐）",
            "mcnemar": {"a_wrong_b_right": n01, "a_right_b_wrong": n10,
                        "p_exact_two_sided": round(p_mc, 4)},
            "paired_bootstrap": bs,
            "verdict": ("差异显著（CI 不跨 0 且 McNemar p<0.05）"
                        if (bs["acc"]["ci95_pp"][0] > 0 or bs["acc"]["ci95_pp"][1] < 0)
                        and p_mc < 0.05 else
                        "**差异不显著**：Acc 的 95% CI 跨 0，不能宣称分类导向更好"),
        }
        pd.DataFrame([
            {"metric": "acc", **bs["acc"]}, {"metric": "f1_macro", **bs["f1_macro"]},
        ]).to_csv(OUT_BOOT, index=False, encoding="utf-8-sig")
        logger.info("McNemar：a错b对=%d，a对b错=%d，p=%.4f", n01, n10, p_mc)
        logger.info("bootstrap Acc 差值 %+.3f pp，95%%CI [%+.3f, %+.3f]",
                    bs["acc"]["mean_diff_pp"], *bs["acc"]["ci95_pp"])
        logger.info("结论：%s", report["stats"]["verdict"])

    report["total_seconds"] = round(time.time() - t_start, 1)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    logger.info("完成 %.1fs → %s", report["total_seconds"], OUT_JSON.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
