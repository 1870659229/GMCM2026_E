"""Q2-T28 模块级消融 × 多随机种子 × 缺失敏感度轴。

**为什么要重做 t11**：`t11_module_ablation.py`（已归档）跑出五组 G0~G4，但
① 只有**单个种子**（seed=42）；② 只在 4 个温和场景（complete / 三类 r=0.3 mid）上评估，
差异全 ≤1.1 pp < 验证集标准误 1.77 pp，**读不出归因**。

根因不是种子少，而是**扰动太轻**：模块 C（掩码训练/缺失增强）的价值本就体现在重度缺失上——
`t23_degradation_fits.csv` 实测冻特征主干在文本缺失 r=0.7 时 ΔPearson = 0.0671，
多模态微调仅 0.0037（≈18×），而 t11 最重只测到 r=0.3。故本脚本把评价轴换成
**缺失敏感度**：r ∈ {0.1, 0.3, 0.5, 0.7} × 7 种缺失组合 + 3 模态 × 3 位置。

**五组定义**（与 `config.MODULE_ABLATION_GROUPS` 一致；E=缺失嵌入，G=动态门控，C=掩码训练）：

| 组 | E | G | C | 说明 |
|---|---|---|---|---|
| G0 | ✗ | ✗ | ✗ | 最朴素 Transformer（缺失仅注意力屏蔽） |
| G1 | ✓ | ✗ | ✗ | 仅缺失嵌入 |
| G2 | ✓ | ✗ | ✓ | 缺失嵌入 + 掩码训练 |
| G3 | ✓ | ✓ | ✗ | 缺失嵌入 + 动态门控 |
| G4 | ✓ | ✓ | ✓ | 完整主干 |

**权重来源**（seed 42 全部复用已定稿权重，只补 seed 43/44）：
  G0/G1/G2 → `output/q2/variants/mat_G{0,1,2}[_s<seed>].pt`（本脚本训练）
  G3       → `output/q3/mat_q3_noaug[_s<seed>].pt`（s43/s44 已存在，白捡）
  G4       → seed42 复用 `mat_full.pt`；s43/s44 由本脚本训练存 `variants/mat_G4_s<seed>.pt`

**产出**（逐样本预测一并落盘，供 `t29` 做配对 bootstrap）：
  output/q2/t28_module_seeds/<group>_s<seed>.npz   逐条件逐样本 cls/reg（形状 (n_cond, 728)）
  output/q2/t28_module_seeds/<group>_s<seed>.csv   逐条件四项指标
  output/q2/t28_module_seeds/meta.json             条件清单 + 训练/耗时记录

运行（逐种子一次；三种子可并行）：
  GMCM_SEED=42 python code/q2/t28_module_ablation_seeds.py
  GMCM_SEED=43 python code/q2/t28_module_ablation_seeds.py
  GMCM_SEED=44 python code/q2/t28_module_ablation_seeds.py
  GMCM_FULL_EPOCHS=1 GMCM_FULL_PATIENCE=1 GMCM_SEED=43 ... --groups G1   # smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
logger = logging.getLogger("t28_module_seeds")

# ---------------------------------------------------------------- 常量
CANONICAL_SEED = 42                    # 已有定稿权重对应的种子（其余种子需补训）
EVAL_SEED_OFFSET = F.EVAL_SEED_OFFSET  # 1：与 t5_full.eval_injected 同种子，保证条件可比
RESULT_DIR = C.OUT_DIR / "t28_module_seeds"
RATIOS: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)
TYPE_GROUPS: Tuple[Tuple[str, Tuple[int, ...]], ...] = F.ABLATION_TYPES
SPANS: Tuple[str, ...] = F.ABLATION_SPANS
SPAN_MODS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (("T", (0,)), ("A", (1,)), ("V", (2,)))
SPAN_RATIO = F.SPAN_REF_RATIO          # 0.3
METRIC_KEYS: Tuple[str, ...] = ("acc", "f1_macro", "f1_weighted", "mae", "pearson")


# ---------------------------------------------------------------- 条件网格
def build_conditions() -> List[Dict[str, Any]]:
    """评价网格：完整输入 + 类型×比例（随机位置）+ 模态×位置（r=0.3）。"""
    conds: List[Dict[str, Any]] = [{"name": "complete", "ratio": 0.0,
                                    "combo": "-", "mods": (), "span": "random"}]
    for combo, mods in TYPE_GROUPS:
        for r in RATIOS:
            conds.append({"name": f"{combo}_r{int(r * 100)}_random", "ratio": r,
                          "combo": combo, "mods": mods, "span": "random"})
    for combo, mods in SPAN_MODS:
        for span in SPANS:
            conds.append({"name": f"{combo}_r{int(SPAN_RATIO * 100)}_{span}",
                          "ratio": SPAN_RATIO, "combo": combo, "mods": mods, "span": span})
    return conds


# ---------------------------------------------------------------- 权重路径
def weight_path(group: str, seed: int) -> Path:
    """该组在该种子下的权重路径（seed 42 复用定稿权重）。"""
    variant_dir = C.T11_VARIANT_DIR
    if group == "G3":
        base = C.Q3_NOAUG_CKPT
        return base if seed == CANONICAL_SEED else base.with_name(f"{base.stem}_s{seed}.pt")
    if group == "G4" and seed == CANONICAL_SEED:
        return C.FULL_CKPT
    tag = "" if seed == CANONICAL_SEED else f"_s{seed}"
    return variant_dir / f"mat_{group}{tag}.pt"


def obtain_model(group: str, use_miss_embed: bool, use_gate: bool, use_mask_train: bool,
                 tr: Dict[str, np.ndarray], va: Dict[str, np.ndarray],
                 inj: Dict[str, float], retrain: bool,
                 save_weights: bool = True) -> Tuple[MAT, Dict[str, Any]]:
    """加载或训练该组权重；`retrain=True` 时忽略已有权重强制重训。"""
    S.set_seed(C.SEED)
    model = MAT(gate_mode="learned" if use_gate else "uniform",
                use_miss_embed=use_miss_embed)
    path = weight_path(group, C.SEED)
    meta: Dict[str, Any] = {"group": group, "seed": C.SEED, "weight_path": str(path),
                            "params": count_params(model)}
    if path.is_file() and not retrain:
        model.load_state_dict(torch.load(path, map_location=torch.device("cpu")))
        meta.update({"weight_source": "reused", "train_seconds": None})
        logger.info("[%s s%d] 复用权重 %s", group, C.SEED, path.name)
        return model, meta
    t0 = time.time()
    res = F.train_full(model, tr, va, inj,
                       miss_prob=C.MISS_AUG_PROB if use_mask_train else 0.0)
    meta.update({"weight_source": "trained", "train_seconds": round(time.time() - t0, 1),
                 "best_epoch": res["best"]["epoch"], "full_input_acc": res["best"]["acc"]})
    if save_weights:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
    logger.info("[%s s%d] 训练完成：最优第 %d 轮 acc=%.4f（%.1fs）%s",
                group, C.SEED, res["best"]["epoch"], res["best"]["acc"],
                meta["train_seconds"], "" if save_weights else "［smoke：权重未落盘］")
    return model, meta


# ---------------------------------------------------------------- 评估
def eval_condition(model: MAT, va: Dict[str, np.ndarray], cond: Dict[str, Any]
                   ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """按条件注入缺失后评估，同时返回四项指标与逐样本预测。"""
    rng = np.random.default_rng(C.SEED + EVAL_SEED_OFFSET)
    audio = va["audio"].copy()
    vision = va["vision"].copy()
    masks = {k: va["masks"][k].copy() for k in C.MODALITIES}
    if cond["ratio"] > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j],
                              {k: masks[k][j] for k in C.MODALITIES},
                              rng, cond["ratio"], cond["mods"], span=cond["span"])
    feats = {"text": va["text"], "audio": audio, "vision": vision}

    regs: List[np.ndarray] = []
    clss: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, feats["text"].shape[0], C.EVAL_BATCH_SIZE):
            b = np.arange(i, min(i + C.EVAL_BATCH_SIZE, feats["text"].shape[0]))
            f, mk = S.batch_tensors(feats, masks, b, C.DEVICE)
            out = model(f, mk)
            regs.append(out["reg"].detach().to("cpu").numpy())
            clss.append(out["cls"].argmax(dim=-1).detach().to("cpu").numpy())
    reg = np.concatenate(regs)
    cls = np.concatenate(clss)
    met = S.compute_metrics(reg, cls, va["reg"], va["cls"])
    return met, {"reg": reg.astype(np.float32), "cls": cls.astype(np.int64)}


def run_group(group: str, flags: Sequence[bool], tr: Dict[str, np.ndarray],
              va: Dict[str, np.ndarray], inj: Dict[str, float],
              conds: List[Dict[str, Any]], retrain: bool, out_dir: Path,
              save_weights: bool = True) -> Dict[str, Any]:
    """单组跑完整网格并落盘。"""
    use_miss_embed, use_gate, use_mask_train = flags
    model, meta = obtain_model(group, use_miss_embed, use_gate, use_mask_train,
                               tr, va, inj, retrain, save_weights)
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    reg_mat = np.zeros((len(conds), va["reg"].size), dtype=np.float32)
    cls_mat = np.zeros((len(conds), va["cls"].size), dtype=np.int64)
    for ci, cond in enumerate(conds):
        met, pred = eval_condition(model, va, cond)
        rows.append({"group": group, "seed": C.SEED, "condition": cond["name"],
                     "ratio": cond["ratio"], "combo": cond["combo"],
                     "modalities": "+".join(C.MODALITIES[i] for i in cond["mods"]) or "-",
                     "span": cond["span"], **met})
        reg_mat[ci] = pred["reg"]
        cls_mat[ci] = pred["cls"]
    meta["eval_seconds"] = round(time.time() - t0, 1)
    meta["n_conditions"] = len(conds)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{group}_s{C.SEED}"
    pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(out_dir / f"{stem}.npz",
                        reg=reg_mat, cls=cls_mat,
                        cond=np.array([c["name"] for c in conds]),
                        true_cls=va["cls"].astype(np.int64),
                        true_reg=va["reg"].astype(np.float32))
    logger.info("[%s s%d] 网格完成 %d 条件（%.1fs）→ %s",
                group, C.SEED, len(conds), meta["eval_seconds"], f"{stem}.csv")
    return meta


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="Q2 模块消融 × 多种子 × 缺失敏感度轴")
    ap.add_argument("--groups", default="", help="只跑指定组，逗号分隔（如 G0,G1）；默认全部")
    ap.add_argument("--retrain", action="store_true", help="忽略已有权重强制重训")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：3 个条件 + 权重不落盘 + 结果写 t28_smoke/")
    args = ap.parse_args()
    wanted = {g.strip() for g in args.groups.split(",") if g.strip()}

    conds = build_conditions()
    out_dir = RESULT_DIR
    if args.smoke:
        keep = {"complete", f"T_r{int(0.7 * 100)}_random", f"V_r{int(SPAN_RATIO * 100)}_head"}
        conds = [c for c in conds if c["name"] in keep]
        out_dir = C.OUT_DIR / "t28_smoke"
    logger.info("种子=%d｜条件数=%d｜输出目录=%s｜权重落盘=%s",
                C.SEED, len(conds), out_dir.name, not args.smoke)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(tr)
    F.build_masks(va)
    base = M.baseline_stats(tr["audio"], tr["vision"])
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))

    metas: List[Dict[str, Any]] = []
    for group, e, g, c, desc in C.MODULE_ABLATION_GROUPS:
        if wanted and group not in wanted:
            continue
        metas.append({"desc": desc, **run_group(group, (e, g, c), tr, va, inj, conds,
                                                args.retrain, out_dir,
                                                save_weights=not args.smoke)})

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"meta_s{C.SEED}.json"
    meta_path.write_text(json.dumps({
        "seed": C.SEED, "n_conditions": len(conds), "smoke": bool(args.smoke),
        "conditions": conds, "groups": metas,
        "injection": inj, "device": C.DEVICE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("元信息 → %s", meta_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
