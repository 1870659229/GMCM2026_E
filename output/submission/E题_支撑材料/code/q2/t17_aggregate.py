"""Q2-T17 聚合：多变体 × 多种子结果汇总 + 种子级集成评估（本机运行）。

输入：`GMCM_T17_OUT`（默认 output/q2/t17_results_12s）下每个 `<variant>_s<seed>/` 目录，
  含 metrics.json 与 valid_pred.npz（由 t17_variant_gpu.py 产出）。

输出（同目录）：
  t17_summary.csv          逐 run 明细
  t17_variant_stats.csv    逐变体 mean±sd（best 指标）
  t17_seed_ensemble.csv    逐变体种子集成（cls_prob/reg 跨种子平均）后的完整输入指标
  t17_ensemble_report.json 含跨变体组合（两两 / 全体）的集成指标

运行：python code/q2/t17_aggregate.py
"""

from __future__ import annotations

import itertools
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t17_aggregate")

ROOT = C.T17_OUT_DIR        # 可用环境变量 GMCM_T17_OUT 覆盖（见 config.py）
DIR_RE = re.compile(r"^(?P<variant>[a-z_]+)_s(?P<seed>\d+)$")
BEST_KEYS = ("acc", "f1_macro", "f1_weighted", "mae", "pearson")


def collect_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for d in sorted(ROOT.iterdir()):
        m = DIR_RE.match(d.name)
        if not m or not (d / "metrics.json").is_file():
            continue
        meta = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        run: Dict[str, Any] = {"dir": d, "variant": m.group("variant"),
                               "seed": int(m.group("seed")),
                               "best": meta.get("train", {}).get("best", {}),
                               "epochs_used": len(meta.get("train", {}).get("history", [])),
                               "seconds": meta.get("total_seconds"),
                               "params": meta.get("params_total"),
                               "uni_lambda": meta.get("uni_lambda"),
                               "recon_lambda": meta.get("recon_lambda"),
                               "sched": meta.get("sched"),
                               "label_smooth": meta.get("label_smooth")}
        pred_file = d / "valid_pred.npz"
        run["pred"] = dict(np.load(pred_file)) if pred_file.is_file() else None
        runs.append(run)
    return runs


def metrics_from(pred_reg: np.ndarray, pred_prob: np.ndarray,
                 true_reg: np.ndarray, true_cls: np.ndarray) -> Dict[str, float]:
    return S.compute_metrics(pred_reg, pred_prob.argmax(axis=-1), true_reg, true_cls)


def main() -> int:
    runs = collect_runs()
    if not runs:
        logger.error("在 %s 下未找到任何 run（需 <variant>_s<seed>/metrics.json）", ROOT)
        return 1
    logger.info("共 %d 个 run", len(runs))

    rows = [{"variant": r["variant"], "seed": r["seed"], **{k: r["best"].get(k) for k in BEST_KEYS},
             "epochs": r["epochs_used"], "seconds": r["seconds"],
             "uni_lambda": r["uni_lambda"], "recon_lambda": r["recon_lambda"],
             "sched": r["sched"], "label_smooth": r["label_smooth"]} for r in runs]
    pd.DataFrame(rows).to_csv(ROOT / "t17_summary.csv", index=False, encoding="utf-8-sig")

    stats = []
    variants = sorted({r["variant"] for r in runs})
    for v in variants:
        rs = [r for r in runs if r["variant"] == v and r["best"]]
        if not rs:
            continue
        stats.append({
            "variant": v, "n_seeds": len(rs),
            **{f"{k}_mean": round(float(np.mean([r["best"][k] for r in rs])), 4) for k in BEST_KEYS},
            **{f"{k}_sd": round(float(np.std([r["best"][k] for r in rs])), 4) for k in BEST_KEYS},
        })
    stat_df = pd.DataFrame(stats)
    stat_df.to_csv(ROOT / "t17_variant_stats.csv", index=False, encoding="utf-8-sig")
    logger.info("逐变体统计:\n%s", stat_df.to_string(index=False))

    # ---------------- 种子级集成（同变体跨种子平均软概率/回归值） ----------------
    ens_rows: List[Dict[str, Any]] = []
    ens_store: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in variants:
        rs = [r for r in runs if r["variant"] == v and r["pred"] is not None]
        if len(rs) < 2:
            continue
        prob = np.mean([r["pred"]["cls_prob"] for r in rs], axis=0)
        reg = np.mean([r["pred"]["reg"] for r in rs], axis=0)
        true_cls = rs[0]["pred"]["cls_true"]
        true_reg = rs[0]["pred"]["reg_true"]
        met = metrics_from(reg, prob, true_reg, true_cls)
        ens_rows.append({"combo": f"{v}({len(rs)}seeds)", **met})
        ens_store[v] = (reg, prob, true_reg, true_cls)
        # 逐种子单模指标也列出，便于看种子间波动
        for r in rs:
            met1 = metrics_from(r["pred"]["reg"], r["pred"]["cls_prob"],
                                r["pred"]["reg_true"], r["pred"]["cls_true"])
            ens_rows.append({"combo": f"{v}_s{r['seed']}", **met1})
    if ens_rows:
        pd.DataFrame(ens_rows).to_csv(ROOT / "t17_seed_ensemble.csv",
                                      index=False, encoding="utf-8-sig")

    # ---------------- 跨变体组合（基于各自种子集成结果再平均） ----------------
    report: Dict[str, Any] = {"seed_ensemble": ens_rows}
    if len(ens_store) >= 2:
        combos = []
        keys = list(ens_store)
        for k in (2, len(keys)):
            for combo in itertools.combinations(keys, k):
                regs = [ens_store[c][0] for c in combo]
                probs = [ens_store[c][1] for c in combo]
                met = metrics_from(np.mean(regs, axis=0), np.mean(probs, axis=0),
                                   ens_store[combo[0]][2], ens_store[combo[0]][3])
                combos.append({"combo": "+".join(combo), **met})
        report["cross_variant"] = combos
        pd.DataFrame(combos).to_csv(ROOT / "t17_cross_variant_ensemble.csv",
                                    index=False, encoding="utf-8-sig")
        logger.info("跨变体集成:\n%s",
                    pd.DataFrame(combos).to_string(index=False))
    (ROOT / "t17_ensemble_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("聚合完成 → %s", ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
