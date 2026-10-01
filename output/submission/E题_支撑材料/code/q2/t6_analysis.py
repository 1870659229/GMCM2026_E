"""Q2-T6 补充分析：模态可用性、门控分化、按缺失严重度的错误率（建模报告 §6.5）。

三项分析（全部基于已训好的全量档权重 mat_full.pt，不重新训练）：
  1) 模态可用性：只保留单模态 / 双模态可见，其余整体屏蔽 —— 回答"各模态各自贡献多少"，
     为 §6.4 的"缺失类型"规律提供下界参照（这是比"缺一个"更强的探针）。
  2) 门控分化：给三模态设置不同可用率，观察门控权重是否随可用率下降（验证"动态门控"）。
  3) 按缺失严重度的错误率：用建模层掩码的有效位置数分桶，看自然缺失越重的样本是否越难。

产出：output/q2/tables/t6_modality_availability.csv、t6_gate_vs_missing.csv、t6_error_by_severity.csv
运行：python code/q2/t6_analysis.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_mat import MAT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t6_analysis")

# 模态可用性配置：名称 → 保留可见的模态索引 {0:text, 1:audio, 2:vision}
AVAILABILITY_SETS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("ALL", (0, 1, 2)),
    ("T_only", (0,)),
    ("A_only", (1,)),
    ("V_only", (2,)),
    ("T+A", (0, 1)),
    ("T+V", (0, 2)),
    ("A+V", (1, 2)),
    ("none", ()),
)
SEVERITY_BINS = (0, 55, 65, 75, 85, 151)   # 三模态合计有效位置数（理论上限 150）分箱
GATE_MISS_RATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def mask_out(mods: Tuple[int, ...], valid: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """只保留 mods 中的模态可见，其余在**掩码层**整体屏蔽（不伪造特征）。"""
    names = C.MODALITIES
    return {m: (valid[m].copy() if i in mods else np.zeros_like(valid[m]))
            for i, m in enumerate(names)}


def eval_availability(model: MAT, valid: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """逐可用性配置评估（同一模型、同一验证集）。"""
    rows: List[Dict[str, Any]] = []
    for name, mods in AVAILABILITY_SETS:
        masks = mask_out(mods, valid["masks"])
        pred = S.predict(model, {"text": valid["text"], "audio": valid["audio"],
                                 "vision": valid["vision"]}, masks, batch_size=C.EVAL_BATCH_SIZE)
        met = S.compute_metrics(pred["reg"], pred["cls"], valid["reg"], valid["cls"])
        rows.append({"available": name, "gate_text": float(pred["gate"][:, 0].mean()),
                     "gate_audio": float(pred["gate"][:, 1].mean()),
                     "gate_vision": float(pred["gate"][:, 2].mean()), **met})
        logger.info("[可用性] %-7s acc=%.4f f1=%.4f mae=%.4f pearson=%.4f",
                    name, met["acc"], met["f1_macro"], met["mae"], met["pearson"])
    return rows


def gate_curve(model: MAT, valid: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """人为设定各模态可用率，观察门控是否随可用率单调下降。"""
    rows: List[Dict[str, Any]] = []
    for rate in GATE_MISS_RATES:
        masks = mask_out((0, 1, 2), valid["masks"])
        keep = int(round((1.0 - rate) * C.MAX_POS))
        for m in ("audio", "vision"):
            mk = masks[m].copy()
            mk[:, keep:] = False
            masks[m] = mk
        pred = S.predict(model, {"text": valid["text"], "audio": valid["audio"],
                                 "vision": valid["vision"]}, masks, batch_size=C.EVAL_BATCH_SIZE)
        rows.append({"av_keep_rate": 1.0 - rate,
                     "gate_text": float(pred["gate"][:, 0].mean()),
                     "gate_audio": float(pred["gate"][:, 1].mean()),
                     "gate_vision": float(pred["gate"][:, 2].mean())})
        logger.info("[门控] 视听保留 %.0f%% → 门控 T=%.3f A=%.3f V=%.3f", (1 - rate) * 100,
                    rows[-1]["gate_text"], rows[-1]["gate_audio"], rows[-1]["gate_vision"])
    return rows


def error_by_severity(model: MAT, valid: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """按自然缺失严重度分桶统计错误率（掩码层有效位置数，不额外注入）。"""
    pred = S.predict(model, {"text": valid["text"], "audio": valid["audio"],
                             "vision": valid["vision"]}, valid["masks"],
                     batch_size=C.EVAL_BATCH_SIZE)
    valid_cnt = sum(valid["masks"][m].sum(axis=1) for m in C.MODALITIES)
    err_cls = (pred["cls"] != valid["cls"]).astype(float)
    err_reg = np.abs(pred["reg"] - valid["reg"])
    rows: List[Dict[str, Any]] = []
    for lo, hi in zip(SEVERITY_BINS[:-1], SEVERITY_BINS[1:]):
        sel = (valid_cnt >= lo) & (valid_cnt < hi)
        if not sel.any():
            continue
        rows.append({"valid_pos_lo": int(lo), "valid_pos_hi": int(hi), "n": int(sel.sum()),
                     "acc": float(1.0 - err_cls[sel].mean()),
                     "error_rate": float(err_cls[sel].mean()),
                     "mae": float(err_reg[sel].mean()),
                     "mean_valid_pos": float(valid_cnt[sel].mean())})
        logger.info("[严重度] 有效位置 %d~%d (n=%d) acc=%.4f mae=%.4f",
                    lo, hi, rows[-1]["n"], rows[-1]["acc"], rows[-1]["mae"])
    return rows


def pooled_mean(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """掩码均值池化 (N,L,D)+(N,L) → (N,D)；无有效位置时回落到全序列均值。"""
    v = mask[..., None].astype(np.float32)
    cnt = v.sum(axis=1)
    pooled = (arr * v).sum(axis=1) / np.maximum(cnt, 1.0)
    empty = (cnt[:, 0] == 0)
    if empty.any():
        pooled[empty] = arr[empty].mean(axis=1)
    return pooled.astype(np.float32)


def ridge_solve(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """闭式岭回归（含截距项），避免引入额外依赖。"""
    xb = np.concatenate([x, np.ones((x.shape[0], 1), np.float32)], axis=1)
    gram = xb.T @ xb + lam * np.eye(xb.shape[1], dtype=np.float32)
    return np.linalg.solve(gram, xb.T @ y)


def apply_ridge(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    xb = np.concatenate([x, np.ones((x.shape[0], 1), np.float32)], axis=1)
    return xb @ w


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def linear_probe(tr: Dict[str, np.ndarray], va: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """线性探针基线：掩码均值池化 → 闭式岭回归，度量各模态特征自身的可用性上限。

    用途：判断"某模态贡献低"是融合层没学好，还是特征层信息量本就有限。
    """
    rows: List[Dict[str, Any]] = []
    for m in C.MODALITIES:
        if m == "text":
            mtr, mva = tr["text_mask"], va["text_mask"]
        else:
            mtr, mva = M.signal_mask(tr[m]), M.signal_mask(va[m])
        xtr = pooled_mean(tr[m], mtr)
        xva = pooled_mean(va[m], mva)
        w = ridge_solve(xtr, tr["reg"], lam=1.0)
        rows.append({"modality": m, "dim": int(xtr.shape[1]),
                     "pearson": _pearson(apply_ridge(w, xva), va["reg"])})
        logger.info("[线性探针] %-6s dim=%3d Pearson=%.4f", m, rows[-1]["dim"], rows[-1]["pearson"])
    return rows


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    S.set_seed(C.SEED)
    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(va)
    F.build_masks(tr)

    model = MAT()
    model.load_state_dict(torch.load(C.FULL_CKPT, map_location=torch.device(C.DEVICE)))
    model.to(C.DEVICE).eval()
    logger.info("载入全量档权重: %s（设备 %s）", C.FULL_CKPT.name, C.DEVICE)

    avail = eval_availability(model, va)
    gate = gate_curve(model, va)
    sev = error_by_severity(model, va)
    probe = linear_probe(tr, va)
    pd.DataFrame(avail).to_csv(C.AVAILABILITY_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(gate).to_csv(C.GATE_CURVE_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(sev).to_csv(C.SEVERITY_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(probe).to_csv(C.PROBE_CSV, index=False, encoding="utf-8-sig")
    logger.info("产出 → %s / %s / %s / %s", C.AVAILABILITY_CSV.name, C.GATE_CURVE_CSV.name,
                C.SEVERITY_CSV.name, C.PROBE_CSV.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
