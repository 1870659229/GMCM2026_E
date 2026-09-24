"""Q2-T11 模块级消融：缺失嵌入 / 动态门控 / 掩码训练 的单独贡献（控制变量法）。

动机：`t5_full` 的 32 组矩阵回答的是"缺失越重越差"（**条件**消融），
回答不了"每个改进点各自值多少"（**模块**消融）。本脚本补齐后者。

五个组（定义见 `config.MODULE_ABLATION_GROUPS`）：

| 组 | 缺失嵌入 E | 动态门控 G | 掩码训练 C | 说明 | 权重来源 |
|---|---|---|---|---|---|
| G0 | ❌ | ❌ | ❌ | 最朴素 Transformer，缺失仅做注意力屏蔽 | 本脚本训练 |
| G1 | ✅ | ❌ | ❌ | 仅缺失嵌入（结构） | 本脚本训练 |
| G2 | ✅ | ❌ | ✅ | 缺失嵌入 + 掩码训练（数据层） | 本脚本训练 |
| G3 | ✅ | ✅ | ❌ | 缺失嵌入 + 动态门控（结构层） | 复用 `mat_q3_noaug.pt` |
| G4 | ✅ | ✅ | ✅ | 完整模型（现有 Q2 主干） | 复用 `mat_full.pt` |

**模块贡献分解**（以 G1 为共同参照，逐项可读）：
  E 的贡献 = G1 − G0 ｜ C 的贡献 = G2 − G1 ｜ G 的贡献 = G3 − G1 ｜ C×G 协同 = G4 − G1

评估协议：
  - 4 个统一场景（`config.SCENARIOS`：完整 / T-30%-mid / A-30%-mid / V-30%-mid），四项指标
  - 另在完整模型 G4 上跑"3 模态 × 3 位置"矩阵，把 v1 中"位置规律仅覆盖文本"
    的缺口补齐为 T / A / V 全模态

产出：output/q2/t11_module_ablation_metrics.json、tables/t11_module_scenarios.csv、
      tables/t11_module_matrix.csv、output/q2/variants/mat_G*.pt
运行：python code/q2/t11_module_ablation.py                 # 全部 5 组
      python code/q2/t11_module_ablation.py --groups G3,G4  # 只评估已有权重的两组（回归验证）
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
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
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t11_module_ablation")

# 已有权重的组：G3 = 无缺失增强主干（Q3 对照），G4 = Q2 主干（含缺失增强）
PRETRAINED: Dict[str, Path] = {"G3": C.Q3_NOAUG_CKPT, "G4": C.FULL_CKPT}

# 模块贡献分解：(标签, 被检组, 参照组)
CONTRIB_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("E_missing_embed", "G1", "G0"),
    ("C_mask_training", "G2", "G1"),
    ("G_dynamic_gate", "G3", "G1"),
    ("CxG_joint", "G4", "G1"),
)

POSITION_MODALITIES: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("T", (0,)), ("A", (1,)), ("V", (2,)),
)


def build_model(use_miss_embed: bool, use_gate: bool) -> MAT:
    """按模块开关构造 MAT（关闭门控即固定等权，关闭缺失嵌入即退化为注意力屏蔽）。"""
    return MAT(gate_mode="learned" if use_gate else "uniform",
               use_miss_embed=use_miss_embed)


def module_label(use_miss_embed: bool, use_gate: bool, use_mask_train: bool) -> str:
    """模块开关 → 可读标签（如 'E+G+C'）。"""
    parts = [n for n, on in (("E", use_miss_embed), ("G", use_gate), ("C", use_mask_train)) if on]
    return "+".join(parts) if parts else "none"


def variant_path(group: str) -> Path:
    C.T11_VARIANT_DIR.mkdir(parents=True, exist_ok=True)
    return C.T11_VARIANT_DIR / f"mat_{group}.pt"


def obtain_model(group: str, use_miss_embed: bool, use_gate: bool, use_mask_train: bool,
                 tr: Dict[str, np.ndarray], va: Dict[str, np.ndarray],
                 inj: Dict[str, float]) -> Tuple[MAT, Dict[str, Any]]:
    """取得该组的模型：已有权重则加载，否则训练并保存。"""
    model = build_model(use_miss_embed, use_gate)
    ckpt = PRETRAINED.get(group)
    if ckpt is None:
        vp = variant_path(group)
        ckpt = vp if vp.exists() else None      # 本脚本此前训过则直接复用，便于分批运行
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
        logger.info("[%s] 复用现成权重 %s", group, ckpt.name)
        return model, {"weight_source": ckpt.name, "train_seconds": None}
    t0 = time.time()
    res = F.train_full(model, tr, va, inj,
                       miss_prob=C.MISS_AUG_PROB if use_mask_train else 0.0)
    seconds = round(time.time() - t0, 1)
    torch.save(model.state_dict(), variant_path(group))
    logger.info("[%s] 训练完成：最优第 %d 轮 acc=%.4f（%.1fs）",
                group, res["best"]["epoch"], res["best"]["acc"], seconds)
    return model, {"weight_source": "trained", "best_epoch": res["best"]["epoch"],
                   "full_input_acc": res["best"]["acc"], "train_seconds": seconds}


def scenario_metrics(model: MAT, va: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """4 个统一场景评估（复用 t5_full.eval_injected，同种子同注入函数）。"""
    rows: List[Dict[str, Any]] = []
    for sname, frac, mods, span in C.SCENARIOS:
        met = F.eval_injected(model, va, frac, mods, span=span)
        rows.append({"scenario": sname, "missing_frac": frac,
                     "modalities": "+".join(C.MODALITIES[i] for i in mods) if mods else "-",
                     "span": span, **met})
    return rows


def position_matrix(model: MAT, va: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """3 模态 × 3 位置矩阵：补齐 v1 中"位置规律仅覆盖文本"的缺口。"""
    rows: List[Dict[str, Any]] = []
    for mname, mods in POSITION_MODALITIES:
        for span in F.ABLATION_SPANS:
            met = F.eval_injected(model, va, F.SPAN_REF_RATIO, mods, span=span)
            rows.append({"modality": mname, "span": span,
                         "ratio": F.SPAN_REF_RATIO, **met})
            logger.info("[位置 %s/%-4s (%.0f%%)] acc=%.4f 宏F1=%.4f mae=%.4f",
                        mname, span, F.SPAN_REF_RATIO * 100,
                        met["acc"], met["f1_macro"], met["mae"])
    return rows


def contributions(scen_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """按场景计算各模块的单独贡献（准确率差 pp 与 MAE 差）。"""
    table = {(r["group"], r["scenario"]): r for r in scen_rows}
    out: Dict[str, Any] = {}
    for sname, _, _, _ in C.SCENARIOS:
        per: Dict[str, Any] = {}
        for label, gid, ref in CONTRIB_PAIRS:
            a, b = table.get((gid, sname)), table.get((ref, sname))
            if a is None or b is None:
                continue
            per[label] = {"acc_pp": round((a["acc"] - b["acc"]) * 100, 2),
                          "mae_delta": round(a["mae"] - b["mae"], 4)}
        out[sname] = per
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Q2 模块级消融（缺失嵌入 / 动态门控 / 掩码训练）")
    ap.add_argument("--groups", default="", help="只跑指定组，逗号分隔（如 G3,G4）；默认全部")
    args = ap.parse_args()
    wanted = {g.strip() for g in args.groups.split(",") if g.strip()}

    t_start = time.time()
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    S.set_seed(C.SEED)
    logger.info("计算设备: %s", C.DEVICE)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(tr)
    F.build_masks(va)
    base = M.baseline_stats(tr["audio"], tr["vision"])
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))
    logger.info("数据就绪: train=%d valid=%d；注入标定 n_seg=%.2f seg_len=%.2f",
                tr["text"].shape[0], va["text"].shape[0], inj["n_seg_mean"], inj["seg_len_mean"])

    scen_rows: List[Dict[str, Any]] = []
    groups_meta: List[Dict[str, Any]] = []
    full_model: MAT | None = None
    for gid, e, g, c, desc in C.MODULE_ABLATION_GROUPS:
        if wanted and gid not in wanted:
            continue
        logger.info("---- %s：%s ----", gid, desc)
        model, meta = obtain_model(gid, e, g, c, tr, va, inj)
        model.to(C.DEVICE).eval()
        rows = scenario_metrics(model, va)
        for r in rows:
            scen_rows.append({"group": gid, "modules": module_label(e, g, c), **r})
            logger.info("[%s / %-13s] acc=%.4f 宏F1=%.4f mae=%.4f pearson=%.4f",
                        gid, r["scenario"], r["acc"], r["f1_macro"], r["mae"], r["pearson"])
        groups_meta.append({"group": gid, "modules": module_label(e, g, c), "desc": desc,
                            "use_miss_embed": e, "use_gate": g, "use_mask_train": c,
                            "params": count_params(model), **meta})
        if gid == "G4":
            full_model = model

    pd.DataFrame(scen_rows).to_csv(C.T11_SCENARIO_CSV, index=False, encoding="utf-8-sig")

    pos_rows: List[Dict[str, Any]] = []
    if full_model is not None:
        logger.info("---- 位置规律矩阵（G4，3 模态 × head/mid/tail）----")
        pos_rows = position_matrix(full_model, va)
        pd.DataFrame(pos_rows).to_csv(C.T11_MATRIX_CSV, index=False, encoding="utf-8-sig")
    else:
        logger.warning("未评估 G4，跳过位置规律矩阵（用 --groups 指定时属正常）")

    out: Dict[str, Any] = {
        "budget": "module_ablation", "device": C.DEVICE, "seed": C.SEED,
        "groups": groups_meta,
        "scenarios": scen_rows,
        "module_contributions": contributions(scen_rows),
        "position_matrix": pos_rows,
        "injection_params": inj,
        "total_seconds": round(time.time() - t_start, 1),
    }
    C.T11_METRICS.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；产出 → %s / %s",
                out["total_seconds"], C.T11_METRICS.name, C.T11_SCENARIO_CSV.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
