"""Q2-T13 M3S 元采样训练：用 MAML 双层优化提升缺失鲁棒性（arXiv:2210.03428）。

**动机**：现有缺失增强（`t5_full` / `t3_smoke.train_one_epoch`）只做到"随机缺失采样训练"，
即 M3S 论文消融里的 **spl-trn**。而该论文明确显示 **m3s > spl-trn > orig**，差在 meta 部分：

  - **inner loop（support）**：在当前参数上对一批"某缺失模式"的样本做 K 步快速适配，得到 θ*
  - **outer loop（query）**：用 θ* 在另一批（不同缺失模式）样本上算损失，取其梯度更新**原始** θ

这迫使模型学到"缺失模式无关"的表示，而非仅仅"见过更多缺失样本"。

**与赛题的契合**：M3S 处理的是**混合缺失**（各模态按不同缺失率部分缺失），正是附件3 的形态；
论文报告在**中等缺失率（30%~70%）增益最大**，与附件3 实测区间一致。

**实现为 FOMAML**（一阶近似，`create_graph=False`）：显存不翻倍，无需 higher 等额外依赖。
outer 更新沿用同一 AdamW 优化器（把 θ* 处的梯度赋回 θ 的 `.grad` 后再 `opt.step()`），
以保持权重衰减与动量语义与主干一致、保证两模型可比。

产出：output/q2/mat_m3s.pt、t13_m3s_metrics.json、
      tables/t13_m3s_ablation.csv（受控注入矩阵）、tables/t13_m3s_history.csv
运行：python code/q2/t13_meta_sampling.py
"""

from __future__ import annotations

import copy
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as T5  # noqa: E402  （注意：不能起名 F，会覆盖 torch.nn.functional as F）
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t13_m3s")

INNER_LR = 1e-3          # 内层学习率 α（M3S 论文 mmin 设置量级）
INNER_STEPS = 1          # 内层步数 K（K=1 即 FOMAML 常用配置，训练成本约 1.25×）
M3S_EPOCHS = C.FULL_EPOCHS
M3S_PATIENCE = C.FULL_PATIENCE


def build_batch(arrays: Dict[str, np.ndarray], b: np.ndarray, inj: Dict[str, float],
                rng: np.random.Generator, miss_prob: float,
                dev: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor],
                                            torch.Tensor, torch.Tensor]:
    """组装一个 batch（含人工缺失注入），返回 (feats, masks, reg, cls)。"""
    audio = arrays["audio"][b].copy()
    vision = arrays["vision"][b].copy()
    masks = {m: arrays["masks"][m][b].copy() for m in C.MODALITIES}
    for j in range(len(b)):
        if rng.random() < miss_prob:
            M.inject_missing(audio[j], vision[j], masks["audio"][j], masks["vision"][j],
                             rng, inj["n_seg_mean"], inj["seg_len_mean"])
    f, mk = S.batch_tensors({"text": arrays["text"][b], "audio": audio, "vision": vision},
                            masks, np.arange(len(b)), dev)
    return (f, mk,
            torch.as_tensor(arrays["reg"][b], device=dev),
            torch.as_tensor(arrays["cls"][b], device=dev))


def compute_loss(model: MAT, f: Dict[str, torch.Tensor], mk: Dict[str, torch.Tensor],
                 reg_t: torch.Tensor, cls_t: torch.Tensor) -> torch.Tensor:
    """与主干完全一致的多任务损失（L1 + CE）。"""
    out = model(f, mk)
    return (C.LAMBDA_REG * F.l1_loss(out["reg"].float(), reg_t)
            + C.LAMBDA_CLS * F.cross_entropy(out["cls"], cls_t))


def train_one_epoch_m3s(model: MAT, opt: torch.optim.Optimizer, arrays: Dict[str, Any],
                        idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                        dev: torch.device, batch_size: int,
                        miss_prob: float = C.MISS_AUG_PROB) -> float:
    """M3S 元采样单轮：每步消耗两个 batch（support + query），做 FOMAML 更新。"""
    model.train()
    perm = rng.permutation(idx)
    params = [p for p in model.parameters() if p.requires_grad]
    span = 2 * batch_size
    total, nb = 0.0, 0
    for i in range(0, len(perm) - span + 1, span):
        b1, b2 = perm[i:i + batch_size], perm[i + batch_size:i + span]

        # ---- inner loop：在 support batch 上临时适配到当前缺失模式 ----
        saved = [p.detach().clone() for p in params]
        for _ in range(INNER_STEPS):
            f1, mk1, r1, c1 = build_batch(arrays, b1, inj, rng, miss_prob, dev)
            loss_in = compute_loss(model, f1, mk1, r1, c1)
            grads = torch.autograd.grad(loss_in, params, create_graph=False)
            with torch.no_grad():
                for p, g in zip(params, grads):
                    p.sub_(g, alpha=INNER_LR)

        # ---- outer loop：用 θ* 在 query batch 上取梯度，更新原始 θ ----
        f2, mk2, r2, c2 = build_batch(arrays, b2, inj, rng, miss_prob, dev)
        loss_out = compute_loss(model, f2, mk2, r2, c2)
        grads_out = torch.autograd.grad(loss_out, params, create_graph=False)
        with torch.no_grad():
            for p, p0 in zip(params, saved):
                p.copy_(p0)
        for p, g in zip(params, grads_out):
            p.grad = g.detach().clone()
        opt.step()
        opt.zero_grad(set_to_none=True)

        total += float(loss_out.detach())
        nb += 1
    return total / max(nb, 1)


def train_m3s(model: MAT, arrays: Dict[str, Any], valid: Dict[str, np.ndarray],
              inj: Dict[str, float]) -> Dict[str, Any]:
    """M3S 训练主循环：逐轮验证（完整输入 Acc），早停 + 最优权重回滚。"""
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(C.SEED)
    idx = np.arange(arrays["text"].shape[0])
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict[str, Any]] = []
    patience = M3S_PATIENCE
    for ep in range(1, M3S_EPOCHS + 1):
        t0 = time.time()
        loss = train_one_epoch_m3s(model, opt, arrays, idx, inj, rng, dev, C.BATCH_SIZE)
        met = T5.eval_injected(model, valid, 0.0, ())
        elapsed = round(time.time() - t0, 1)
        history.append({"epoch": ep, "train_loss": round(loss, 4),
                        "valid_acc": round(met["acc"], 4), "valid_f1": round(met["f1_macro"], 4),
                        "valid_f1_weighted": round(met["f1_weighted"], 4),
                        "valid_mae": round(met["mae"], 4),
                        "valid_pearson": round(met["pearson"], 4), "seconds": elapsed})
        logger.info("epoch %d/%d loss=%.4f | valid acc=%.4f 宏F1=%.4f 加权F1=%.4f "
                    "mae=%.4f pearson=%.4f | %.1fs", ep, M3S_EPOCHS, loss, met["acc"],
                    met["f1_macro"], met["f1_weighted"], met["mae"], met["pearson"], elapsed)
        if met["acc"] > best["acc"]:
            best = {"acc": met["acc"], "f1_macro": met["f1_macro"],
                    "f1_weighted": met["f1_weighted"], "mae": met["mae"],
                    "pearson": met["pearson"], "epoch": ep}
            best_state = copy.deepcopy(model.state_dict())
            patience = M3S_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                logger.info("早停：第 %d 轮起连续 %d 轮无提升（最优在第 %d 轮）",
                            ep, M3S_PATIENCE, best["epoch"])
                break
    model.load_state_dict(best_state)
    return {"history": history, "best": best}


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("计算设备: %s", C.DEVICE)
    if C.DEVICE == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    for d in (tr, va):
        T5.build_masks(d)
    base = M.baseline_stats(tr["audio"], tr["vision"])
    inj = M.calibrate_injection(base, M.summarize_a3(load_a3_aligned()))
    logger.info("数据: train=%d valid=%d；注入标定 n_seg=%.2f seg_len=%.2f",
                tr["text"].shape[0], va["text"].shape[0], inj["n_seg_mean"], inj["seg_len_mean"])

    model = MAT()
    logger.info("MAT 参数量 %.3fM；M3S 配置 α=%g K=%d，每步消耗 2×%d 样本",
                count_params(model) / 1e6, INNER_LR, INNER_STEPS, C.BATCH_SIZE)
    trained = train_m3s(model, tr, va, inj)
    torch.save(model.state_dict(), C.M3S_CKPT)
    pd.DataFrame(trained["history"]).to_csv(C.M3S_HISTORY_CSV, index=False, encoding="utf-8-sig")
    logger.info("最优权重 → %s（第 %d 轮 acc=%.4f）",
                C.M3S_CKPT, trained["best"]["epoch"], trained["best"]["acc"])

    # ---- 与主干同一 32 组受控注入矩阵，直接可比 ----
    rows = T5.run_ablation(model, va)
    pd.DataFrame(rows).to_csv(C.M3S_ABLATION_CSV, index=False, encoding="utf-8-sig")
    logger.info("消融矩阵 %d 组 → %s", len(rows), C.M3S_ABLATION_CSV.name)

    # ---- 与已有主干逐条件对比（若主干矩阵存在）----
    compare: List[Dict[str, Any]] = []
    if C.ABLATION_CSV.exists():
        old = pd.read_csv(C.ABLATION_CSV)
        key = ["dim", "condition", "ratio", "span"]
        merged = pd.DataFrame(rows).merge(old, on=key, suffixes=("_m3s", "_main"))
        for _, r in merged.iterrows():
            compare.append({
                "dim": r["dim"], "condition": r["condition"], "ratio": r["ratio"],
                "span": r["span"],
                "acc_m3s": r["acc_m3s"], "acc_main": r["acc_main"],
                "acc_delta_pp": round((r["acc_m3s"] - r["acc_main"]) * 100, 2),
                "mae_m3s": r["mae_m3s"], "mae_main": r["mae_main"],
                "mae_delta": round(r["mae_m3s"] - r["mae_main"], 4),
                "corr_m3s": r["pearson_m3s"], "corr_main": r["pearson_main"],
                "corr_delta_pp": round((r["pearson_m3s"] - r["pearson_main"]) * 100, 2),
            })
        pd.DataFrame(compare).to_csv(C.M3S_VS_MAIN_CSV, index=False, encoding="utf-8-sig")
        deltas = [c["acc_delta_pp"] for c in compare]
        logger.info("对比主干：Acc 差值 均值 %.2f pp / 中位 %.2f pp / >0 的条件 %d/%d",
                    float(np.mean(deltas)), float(np.median(deltas)),
                    sum(1 for d in deltas if d > 0), len(deltas))

    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    out: Dict[str, Any] = {
        "budget": "m3s_meta_sampling", "device": C.DEVICE, "seed": C.SEED,
        "inner_lr": INNER_LR, "inner_steps": INNER_STEPS,
        "params": count_params(model), "injection_params": inj,
        "train": trained, "ablation_n": len(rows), "compare": compare,
        "trivial_baseline": {
            "majority_class": C.CLASS_NAMES[maj],
            "acc": float((va["cls"] == maj).mean()),
            "mae_mean_pred": float(np.abs(va["reg"] - tr["reg"].mean()).mean()),
        },
        "total_seconds": round(time.time() - t_start, 1),
    }
    C.M3S_METRICS.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；产出 → %s", out["total_seconds"], C.M3S_METRICS.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
