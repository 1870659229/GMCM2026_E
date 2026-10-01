"""Q2-T17 实时状态监看：跑批过程中随时查看各 run 进度与最新指标（云端/本机均可）。

用法：
  python code/q2/t17_status.py                # 默认扫 output/q2/t17_results_12s（t17_variant_gpu 输出根）
  GMCM_T17_OUT=output_t17 python code/q2/t17_status.py

输出：每个 run 一行 —— 变体/种子、已完成轮数、当前最优 Acc/MAE/Corr、状态
      （done=metrics.json 已存在；running=无 metrics 但 run.log 在增长；wait=尚未开始）。
      末尾给出逐变体与 base 的快速对照（只统计已完成 run，便于提前判断去留）。
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("t17_status")

ROOT = C.T17_OUT_DIR        # t17_variant_gpu 的输出根（可用 GMCM_T17_OUT 覆盖；见 config.py）
DIR_RE = re.compile(r"^(?P<variant>[a-z_]+)_s(?P<seed>\d+)$")
RUNNING_GRACE_S = 90.0   # run.log 在此时长内被写过，视为"正在跑"


def read_run(d: Path) -> Dict[str, Any]:
    """读取单个 run 的状态与最新指标（metrics.json 优先，否则回退 history.csv）。"""
    out: Dict[str, Any] = {"dir": d.name, "status": "wait", "epochs": 0,
                           "acc": None, "mae": None, "corr": None, "loss": None}
    mf = d / "metrics.json"
    if mf.is_file():
        meta = json.loads(mf.read_text(encoding="utf-8"))
        best = meta.get("train", {}).get("best", {})
        out.update(status="done", epochs=len(meta.get("train", {}).get("history", [])),
                   acc=best.get("acc"), mae=best.get("mae"), corr=best.get("pearson"))
        return out
    hf = d / "history.csv"
    if hf.is_file():
        lines = hf.read_text(encoding="utf-8-sig").strip().splitlines()
        if len(lines) > 1:
            last = lines[-1].split(",")
            cols = lines[0].split(",")
            row = dict(zip(cols, last))
            out.update(epochs=len(lines) - 1, acc=float(row["valid_acc"]),
                       mae=float(row["valid_mae"]), corr=float(row["valid_pearson"]),
                       loss=float(row["train_loss"]))
    lf = d / "run.log"
    if out["status"] != "done":
        age = time.time() - lf.stat().st_mtime if lf.is_file() else 1e9
        out["status"] = "running" if age < RUNNING_GRACE_S else ("stalled" if out["epochs"] else "wait")
    return out


def fmt(x: Optional[float]) -> str:
    return "  -   " if x is None else f"{x:.4f}"


def main() -> int:
    if not ROOT.is_dir():
        logger.error("目录不存在: %s", ROOT)
        return 1
    runs: List[Dict[str, Any]] = []
    for d in sorted(ROOT.iterdir()):
        if d.is_dir() and DIR_RE.match(d.name):
            r = read_run(d)
            r["variant"] = DIR_RE.match(d.name).group("variant")
            r["seed"] = int(DIR_RE.match(d.name).group("seed"))
            runs.append(r)
    if not runs:
        logger.error("未发现任何 <variant>_s<seed>/ 目录")
        return 1

    logger.info("%-14s %6s %6s %8s %8s %8s %8s", "run", "state", "epochs", "acc", "mae", "corr", "last_loss")
    for r in sorted(runs, key=lambda x: (x["variant"], x["seed"])):
        logger.info("%-14s %6s %6d %8s %8s %8s %8s", r["dir"], r["status"], r["epochs"],
                    fmt(r["acc"]), fmt(r["mae"]), fmt(r["corr"]), fmt(r["loss"]))

    done = [r for r in runs if r["status"] == "done" and r["corr"] is not None]
    if done:
        logger.info("\n已完成 run 的逐变体均值（含未跑满种子，仅作趋势参考）：")
        variants = sorted({r["variant"] for r in done})
        base_corr = [r["corr"] for r in done if r["variant"] == "base"]
        for v in variants:
            rs = [r for r in done if r["variant"] == v]
            c = sum(r["corr"] for r in rs) / len(rs)
            a = sum(r["acc"] for r in rs) / len(rs)
            m = sum(r["mae"] for r in rs) / len(rs)
            delta = "" if (v == "base" or not base_corr) else \
                f"  ΔCorr vs base = {c - sum(base_corr) / len(base_corr):+.4f}"
            logger.info("  %-14s n=%d  acc=%.4f  mae=%.4f  corr=%.4f%s", v, len(rs), a, m, c, delta)
        logger.info("\n判赢门槛提示：ΔCorr 需超过 base 的种子标准差（见 t17_variant_stats.csv），否则视为噪声。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
