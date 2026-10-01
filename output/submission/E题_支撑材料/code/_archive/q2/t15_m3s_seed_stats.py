"""M3S 五种子 × 32 组缺失条件的鲁棒性统计（对照冻特征主干）。

**为什么需要**：M3S 的**完整输入**指标与主干无显著差异（Acc 0.6440±0.0043 vs 0.6484，1.02σ），
故其价值必须落在"缺失条件下更稳"。单种子时观察到 27/32 条件优于主干、均值 +0.56 pp，
本脚本用 5 个种子检验该结论是否稳健 —— 若 32 个条件中有多数在 5 个种子上**一致**优于主干，
才算真正的方法增益，而非单次波动。

输入：主干矩阵 `output/q2/tables/t5_ablation_matrix.csv`
      M3S 各种子 `output/q2/cloud/m3s_seeds/<seed>/tables/t13_m3s_ablation.csv`
产出：output/q2/tables/t15_m3s_seed_robustness.csv、output/q2/t15_m3s_seed_stats.json
运行：python code/q2/t15_m3s_seed_stats.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t15_m3s_seeds")

SEED_DIR = C.OUT_DIR / "cloud" / "m3s_seeds"
KEY = ["dim", "condition", "ratio", "span"]
METRICS = ("acc", "f1_macro", "mae", "pearson")


def load_seeds() -> Dict[str, pd.DataFrame]:
    """读取各 seed 的 32 组矩阵；缺文件则跳过。"""
    out: Dict[str, pd.DataFrame] = {}
    for p in sorted(SEED_DIR.glob("*/tables/t13_m3s_ablation.csv")):
        out[p.parent.parent.name] = pd.read_csv(p).set_index(KEY)
        logger.info("载入 seed %s（%d 组）", p.parent.parent.name, len(out[p.parent.parent.name]))
    return out


def main() -> int:
    if not C.ABLATION_CSV.exists():
        logger.error("缺少主干矩阵 %s", C.ABLATION_CSV)
        return 1
    main_df = pd.read_csv(C.ABLATION_CSV).set_index(KEY)
    seeds = load_seeds()
    if not seeds:
        logger.error("未找到任何 seed 矩阵（%s）", SEED_DIR)
        return 1

    rows: List[Dict[str, Any]] = []
    for key in main_df.index:
        if any(key not in df.index for df in seeds.values()):
            continue
        accs = np.array([df.loc[key, "acc"] for df in seeds.values()], dtype=float)
        rec: Dict[str, Any] = {
            "dim": key[0], "condition": key[1], "ratio": key[2], "span": key[3],
            "acc_main": round(float(main_df.loc[key, "acc"]), 4),
            "acc_m3s_mean": round(float(accs.mean()), 4),
            "acc_m3s_sd": round(float(accs.std(ddof=0)), 4),
            "acc_delta_pp": round((float(accs.mean()) - float(main_df.loc[key, "acc"])) * 100, 2),
            # 种子级一致性：该条件在多少个种子上优于主干
            "n_seed_better": int((accs > float(main_df.loc[key, "acc"])).sum()),
            "n_seed": int(accs.size),
        }
        for m in ("mae", "pearson"):
            m_accs = np.array([df.loc[key, m] for df in seeds.values()], dtype=float)
            rec[f"{m}_main"] = round(float(main_df.loc[key, m]), 4)
            rec[f"{m}_m3s_mean"] = round(float(m_accs.mean()), 4)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(C.T15_CSV, index=False, encoding="utf-8-sig")

    deltas = df["acc_delta_pp"].to_numpy()
    better = int((deltas > 0).sum())
    summary: Dict[str, Any] = {
        "n_conditions": int(len(df)),
        "n_seeds": len(seeds),
        "conditions_better_pp": better,
        "conditions_better_ratio": round(better / max(len(df), 1), 4),
        "acc_delta_mean_pp": round(float(deltas.mean()), 2),
        "acc_delta_median_pp": round(float(np.median(deltas)), 2),
        "corr_delta_mean_pp": round(float((df["pearson_m3s_mean"] - df["pearson_main"]).mean() * 100), 2),
        "mae_delta_mean": round(float((df["mae_m3s_mean"] - df["mae_main"]).mean()), 4),
        "seeds": sorted(seeds),
    }
    # 稳健性判据：某条件在 ≥4/5 个种子上优于主干，才算"M3S 在该条件上稳定更优"
    consistent = df[df["n_seed_better"] >= max(len(seeds) - 1, 1)]
    summary["conditions_consistent_gain"] = int(len(consistent))
    summary["consistent_conditions"] = consistent[["condition", "ratio", "span",
                                                   "acc_delta_pp"]].to_dict("records")
    C.T15_METRICS.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")

    logger.info("条件数 %d，种子数 %d", summary["n_conditions"], summary["n_seeds"])
    logger.info("M3S 优于主干的条件：%d/%d（%.0f%%）", better, summary["n_conditions"],
                100 * summary["conditions_better_ratio"])
    logger.info("Acc 差值 均值 %+.2f pp / 中位 %+.2f pp", summary["acc_delta_mean_pp"],
                summary["acc_delta_median_pp"])
    logger.info("Corr 差值 均值 %+.2f pp；MAE 差值 均值 %+.4f",
                summary["corr_delta_mean_pp"], summary["mae_delta_mean"])
    logger.info("在 ≥%d/%d 个种子上一致更优的条件：%d 个", max(len(seeds) - 1, 1), len(seeds),
                summary["conditions_consistent_gain"])
    logger.info("产出 → %s / %s", C.T15_METRICS.name, C.T15_CSV.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
