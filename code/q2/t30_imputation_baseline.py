"""Q2-T30 特征补全法基线：均值补全 / 线性插值 / 零填充 + 无缺失感知融合。

**回答的问题**（评委必问）："缺失感知 + 动态门控"比直接把缺失补上再融合，到底好多少？

**三条基线臂**（与主干同架构、同训练预算、同注入标定，唯一差异是**缺失的处理方式**）：

| 臂 | 训练/评估时的缺失处理 | 融合侧 |
|---|---|---|
| `IMP_zero`  | 缺失位置保持 0，但**掩码全置 True**（模型不知道有缺失） | 普通加权融合 |
| `IMP_mean`  | 缺失位置用该样本该维**已观测位置的均值**填补 | 普通加权融合 |
| `IMP_linear`| 缺失位置沿时间轴**线性插值**（np.interp，端点就近取值） | 普通加权融合 |

"普通加权融合" = `MAT(use_miss_embed=False, gate_mode="learned")`：可用率恒为 1，
门控退化为可学习的静态权重，缺失嵌入关闭——即"补全后当完整数据用"的朴素管线。

**公平性设计**：
  1. 三臂与 G4 主干用**同一注入标定**（`M.calibrate_injection`）与同一 `miss_prob=0.5`
     的训练期增强——注入后**立刻用本臂方法补全**，即"补全流水线"自己也要见过缺失；
  2. 自然缺失（附件2 音/视 54.7%/57.2% 全零行）在数据装载阶段先按本臂方法补全；
  3. 评估网格与 t28 完全一致（complete + 7 组合 × r∈{0.1,0.3,0.5,0.7} + 3 模态 × 3 位置），
     注入种子同为 `C.SEED + 1`，逐样本预测落盘格式与 t28 相同（供 t29 配对 bootstrap）。

预期（依据 `t6_linear_probe.csv`：音/视特征线性探针 Pearson 仅 0.079/0.179）：
补全会**伪造不存在的情感信号**，在重度缺失下应显著劣于缺失感知门控。

产出：output/q2/t30_imputation/<arm>_s<seed>.{npz,csv}、meta_s<seed>.json
运行：GMCM_SEED=42 python code/q2/t30_imputation_baseline.py [--arms IMP_mean,IMP_linear] [--smoke]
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
import torch.nn.functional as NF

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t28_module_ablation_seeds import build_conditions, EVAL_SEED_OFFSET  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t30_impute")

RESULT_DIR = C.OUT_DIR / "t30_imputation"
ARMS: Tuple[str, ...] = ("IMP_zero", "IMP_mean", "IMP_linear")
METRIC_KEYS: Tuple[str, ...] = ("acc", "f1_macro", "f1_weighted", "mae", "pearson")


# ---------------------------------------------------------------- 补全实现
def fill_mean(audio: np.ndarray, vision: np.ndarray,
              amask: np.ndarray, vmask: np.ndarray) -> None:
    """逐样本逐维用已观测位置均值填补（原地）。"""
    for arr, mask in ((audio, amask), (vision, vmask)):
        for j in range(arr.shape[0]):
            valid = mask[j]
            if not valid.any():
                continue
            obs = arr[j][valid]
            hole = ~valid
            if hole.any():
                arr[j][hole] = obs.mean(axis=0)


def fill_linear(audio: np.ndarray, vision: np.ndarray,
                amask: np.ndarray, vmask: np.ndarray) -> None:
    """沿时间轴线性插值填补（np.interp 逐维；端点向外延拓取最近有效值）。"""
    for arr, mask in ((audio, amask), (vision, vmask)):
        for j in range(arr.shape[0]):
            valid = np.where(mask[j])[0]
            if valid.size == 0:
                continue
            hole = np.where(~mask[j])[0]
            if hole.size == 0:
                continue
            for dim in range(arr.shape[2]):
                arr[j][hole, dim] = np.interp(hole, valid, arr[j][valid, dim])


Filler = Dict[str, Any]
FILLERS: Dict[str, Filler] = {
    "IMP_zero": {},                          # 零填充：不补，掩码仍全 True
    "IMP_mean": {"fn": fill_mean},
    "IMP_linear": {"fn": fill_linear},
}


def apply_fill(method: str, audio: np.ndarray, vision: np.ndarray,
               amask: np.ndarray, vmask: np.ndarray) -> None:
    """按方法填补被掩码位置（缺失语义 = mask==False）。"""
    fn = FILLERS[method].get("fn")
    if fn is not None:
        fn(audio, vision, amask, vmask)


def to_imputed_world(d: Dict[str, np.ndarray], method: str) -> Dict[str, np.ndarray]:
    """把一份 arrays（自然缺失口径）转成本臂的输入世界：先补自然缺失，音/视掩码全 True。"""
    audio = d["audio"].copy()
    vision = d["vision"].copy()
    amask = np.ones_like(d["masks"]["audio"], dtype=bool)
    vmask = np.ones_like(d["masks"]["vision"], dtype=bool)
    apply_fill(method, audio, vision, d["masks"]["audio"].copy(), d["masks"]["vision"].copy())
    return {"text": d["text"], "audio": audio, "vision": vision,
            "masks": {"text": d["masks"]["text"], "audio": amask, "vision": vmask},
            "cls": d["cls"], "reg": d["reg"]}


# ---------------------------------------------------------------- 训练（补全臂专用单轮）
def train_one_epoch_imputed(model: MAT, opt: torch.optim.Optimizer,
                            world: Dict[str, np.ndarray], idx: np.ndarray,
                            inj: Dict[str, float], rng: np.random.Generator,
                            dev: torch.device, batch_size: int,
                            miss_prob: float) -> float:
    """与 `t3_smoke.train_one_epoch` 同口径，但注入后按本臂方法补全、掩码保持全 True。"""
    model.train()
    perm = rng.permutation(idx)
    total, nb = 0.0, 0
    for i in range(0, len(perm), batch_size):
        b = perm[i:i + batch_size]
        audio = world["audio"][b].copy()
        vision = world["vision"][b].copy()
        amask = world["masks"]["audio"][b].copy()
        vmask = world["masks"]["vision"][b].copy()
        for j in range(len(b)):
            if rng.random() < miss_prob:
                M.inject_missing(audio[j], vision[j], amask[j], vmask[j], rng,
                                 inj["n_seg_mean"], inj["seg_len_mean"])
        apply_fill(world["method"], audio, vision, amask, vmask)
        masks = {"text": world["masks"]["text"][b], "audio": amask, "vision": vmask}
        feats = {"text": world["text"][b], "audio": audio, "vision": vision}
        f, mk = S.batch_tensors(feats, masks, np.arange(len(b)), dev)
        out = model(f, mk)
        reg_t = torch.as_tensor(world["reg"][b], device=dev)
        cls_t = torch.as_tensor(world["cls"][b], device=dev)
        loss = C.LAMBDA_REG * NF.l1_loss(out["reg"].float(), reg_t) \
            + C.LAMBDA_CLS * NF.cross_entropy(out["cls"], cls_t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def train_full_imputed(model: MAT, tr_world: Dict[str, np.ndarray],
                       va: Dict[str, np.ndarray], inj: Dict[str, float],
                       miss_prob: float) -> Dict[str, Any]:
    """全量训练 + 逐轮完整输入验证 + 早停（复刻 t5_full.train_full 的调度）。"""
    import copy

    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(C.SEED)
    idx = np.arange(tr_world["text"].shape[0])
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = copy.deepcopy(model.state_dict())
    patience = C.FULL_PATIENCE
    for ep in range(1, C.FULL_EPOCHS + 1):
        loss = train_one_epoch_imputed(model, opt, tr_world, idx, inj, rng, dev,
                                       C.BATCH_SIZE, miss_prob)
        met, _ = eval_condition_imputed(model, va, {"ratio": 0.0, "mods": (), "span": "random"})
        if met["acc"] > best["acc"]:
            best = {"acc": met["acc"], "epoch": ep}
            best_state = copy.deepcopy(model.state_dict())
            patience = C.FULL_PATIENCE
        else:
            patience -= 1
        logger.info("epoch %d/%d loss=%.4f | valid acc=%.4f pearson=%.4f",
                    ep, C.FULL_EPOCHS, loss, met["acc"], met["pearson"])
        if patience <= 0:
            logger.info("早停：连续 %d 轮无提升（最优在第 %d 轮）",
                        C.FULL_PATIENCE, best["epoch"])
            break
    model.load_state_dict(best_state)
    return best


# ---------------------------------------------------------------- 评估
def eval_condition_imputed(model: MAT, va_world: Dict[str, np.ndarray],
                           cond: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """注入 → 按本臂补全 → 掩码保持全 True → 前向。"""
    rng = np.random.default_rng(C.SEED + EVAL_SEED_OFFSET)
    audio = va_world["audio"].copy()
    vision = va_world["vision"].copy()
    amask = va_world["masks"]["audio"].copy()
    vmask = va_world["masks"]["vision"].copy()
    if cond["ratio"] > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j],
                              {"text": va_world["masks"]["text"][j],
                               "audio": amask[j], "vision": vmask[j]},
                              rng, cond["ratio"], cond["mods"], span=cond["span"])
    apply_fill(va_world["method"], audio, vision, amask, vmask)
    masks = {"text": va_world["masks"]["text"], "audio": amask, "vision": vmask}
    feats = {"text": va_world["text"], "audio": audio, "vision": vision}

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
    met = S.compute_metrics(reg, cls, va_world["reg"], va_world["cls"])
    return met, {"reg": reg.astype(np.float32), "cls": cls.astype(np.int64)}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="Q2 特征补全法基线（均值/线性插值/零填充）")
    ap.add_argument("--arms", default="", help="只跑指定臂，逗号分隔（默认全部三条）")
    ap.add_argument("--retrain", action="store_true", help="忽略已有权重强制重训")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：3 个条件 + 权重不落盘 + 结果写 t30_smoke/")
    args = ap.parse_args()
    wanted = {a.strip() for a in args.arms.split(",") if a.strip()} or set(ARMS)

    conds = build_conditions()
    out_dir = RESULT_DIR
    if args.smoke:
        keep = {"complete", "T_r70_random", "V_r30_head"}
        conds = [c for c in conds if c["name"] in keep]
        out_dir = C.OUT_DIR / "t30_smoke"
    logger.info("种子=%d｜臂=%s｜条件数=%d｜输出=%s", C.SEED, sorted(wanted), len(conds), out_dir.name)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(tr)
    F.build_masks(va)
    base = M.baseline_stats(tr["audio"], tr["vision"])
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))

    metas: List[Dict[str, Any]] = []
    for method in ARMS:
        if method not in wanted:
            continue
        tr_world = dict(to_imputed_world(tr, method), method=method)
        va_world = dict(to_imputed_world(va, method), method=method)

        S.set_seed(C.SEED)
        model = MAT(gate_mode="learned", use_miss_embed=False)
        stem = f"{method}_s{C.SEED}"
        ckpt = out_dir / f"{stem}.pt"
        meta: Dict[str, Any] = {"arm": method, "seed": C.SEED, "params": count_params(model)}
        if ckpt.is_file() and not args.retrain and not args.smoke:
            model.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
            meta.update({"weight_source": "reused", "train_seconds": None})
            logger.info("[%s s%d] 复用权重", method, C.SEED)
        else:
            t0 = time.time()
            best = train_full_imputed(model, tr_world, va_world, inj, C.MISS_AUG_PROB)
            meta.update({"weight_source": "trained", "train_seconds": round(time.time() - t0, 1),
                         "best_epoch": best["epoch"], "full_input_acc": best["acc"]})
            if not args.smoke:
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt)

        rows: List[Dict[str, Any]] = []
        reg_mat = np.zeros((len(conds), va["reg"].size), dtype=np.float32)
        cls_mat = np.zeros((len(conds), va["cls"].size), dtype=np.int64)
        for ci, cond in enumerate(conds):
            met, pred = eval_condition_imputed(model, va_world, cond)
            rows.append({"group": method, "seed": C.SEED, "condition": cond["name"],
                         "ratio": cond["ratio"], "combo": cond["combo"],
                         "modalities": "+".join(C.MODALITIES[i] for i in cond["mods"]) or "-",
                         "span": cond["span"], **met})
            reg_mat[ci] = pred["reg"]
            cls_mat[ci] = pred["cls"]
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")
        np.savez_compressed(out_dir / f"{stem}.npz", reg=reg_mat, cls=cls_mat,
                            cond=np.array([c["name"] for c in conds]),
                            true_cls=va["cls"].astype(np.int64),
                            true_reg=va["reg"].astype(np.float32))
        metas.append(meta)
        logger.info("[%s s%d] 完成 %d 条件 → %s", method, C.SEED, len(conds), stem)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"meta_s{C.SEED}.json").write_text(json.dumps({
        "seed": C.SEED, "smoke": bool(args.smoke), "arms": metas,
        "injection": inj, "device": C.DEVICE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
