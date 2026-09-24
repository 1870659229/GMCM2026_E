"""Q3-T1 对照主干：不做缺失增强的完整输入主干（建模报告 §7.2 方案 B）。

目的：与 Q2 主干（含测试驱动缺失增强）在**完整输入**验证集上同口径对比，
回答"缺失增强是否以完整输入性能为代价"——该对比本身即论文素材（§7.2）。

两者仅差一个训练开关（miss_prob），数据/结构/超参/早停口径完全一致：
  - Q2 主干  mat_full.pt        miss_prob = C.MISS_AUG_PROB (0.5)
  - Q3 对照  mat_q3_noaug.pt    miss_prob = C.NOAUG_MISS_PROB (0.0)

产出：output/q3/mat_q3_noaug.pt、output/q3/q3_noaug_metrics.json
运行：python code/q3/t1_noaug_trunk.py
"""

from __future__ import annotations

import json
import os
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_noaug")


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    # 多种子支持：GMCM_Q3_TAG 非空时输出文件名加后缀（如 _s43），便于解释稳定性分析
    # 隔离各种子产物；缺省为空串，行为与历史完全一致（覆盖原路径）。
    tag = os.environ.get("GMCM_Q3_TAG", "")
    ckpt_path = (C.Q3_NOAUG_CKPT.with_name(f"{C.Q3_NOAUG_CKPT.stem}{tag}.pt")
                 if tag else C.Q3_NOAUG_CKPT)
    metrics_path = (C.Q3_NOAUG_METRICS.with_name(f"{C.Q3_NOAUG_METRICS.stem}{tag}.json")
                    if tag else C.Q3_NOAUG_METRICS)
    out: Dict[str, Any] = {"budget": "full_noaug", "seed": C.SEED, "device": C.DEVICE,
                           "miss_prob": C.NOAUG_MISS_PROB, "tag": tag}
    logger.info("计算设备: %s", C.DEVICE)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    for d in (tr, va):
        F.build_masks(d)

    base = M.baseline_stats(tr["audio"], tr["vision"])
    from t0_data import load_a3_aligned
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))
    out["injection_params"] = inj

    model = MAT()
    out["model_params"] = count_params(model)
    logger.info("MAT 参数量: %.3fM；miss_prob=%.2f（无缺失增强）",
                count_params(model) / 1e6, C.NOAUG_MISS_PROB)

    trained = F.train_full(model, tr, va, inj, miss_prob=C.NOAUG_MISS_PROB)
    out["train"] = trained
    torch.save(model.state_dict(), ckpt_path)

    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    out["trivial_baseline"] = {
        "majority_class": C.CLASS_NAMES[maj],
        "acc": float((va["cls"] == maj).mean()),
        "mae_mean_pred": float(np.abs(va["reg"] - tr["reg"].mean()).mean()),
    }
    out["best"] = trained["best"]
    out["total_seconds"] = round(time.time() - t_start, 1)
    C.Q3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
    logger.info("最优轮=%d acc=%.4f f1=%.4f mae=%.4f pearson=%.4f；总耗时 %.1fs",
                trained["best"]["epoch"], trained["best"]["acc"], trained["best"]["f1_macro"],
                trained["best"]["mae"], trained["best"]["pearson"], out["total_seconds"])
    logger.info("权重 → %s\n指标 → %s", ckpt_path, metrics_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
