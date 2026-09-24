"""Q2-T22 CORN 序数回归（Conditional Ordinal Regression for Neural Networks）。

**为什么这个方法是"长在数据结构上"的**（依据 `output/q2/t20_datastructure.json`）：
  我们的标签是有序的：Negative(0) < Neutral(1) < Positive(2)，且来自连续强度 [-3,3] 的离散化。
  但当前主干把它当**无序**三分类（CE）+ 独立的 L1 回归——**丢掉了顺序信息**：
  把 Negative 误判为 Neutral（相邻，差 1 档）与误判为 Positive（跨越，差 2 档）在 CE 下惩罚相同。
  CORN（Shi/Cao/Raschka, 2021，arXiv:2110.07180）用条件概率链式分解，让模型输出 K-1 个
  条件二分类 logits：P(y>0|x)、P(y>1|x)，并用条件训练集保证秩一致性（rank consistency），
  无需单调阈值约束。代价极小（输出层由 3 维改 2 维、换损失函数与解码方式）。

数据结构的另外两条也顺带利用：
  - 类别中度不平衡（train 49.2/22.3/28.5%）→ 沿用训练集先验校正（τ=0.25，不碰验证集）；
  - 训练样本仅 3395 → 保留缺失增强与可训练文本塔（与 t17/t21 口径一致，便于横向比较）。

对照：同一脚本提供 `GMCM_T22_MODE=ce`（等效于 t21 base 的 CE+定序无关头）与 `corn` 两种口径，
种子相同、数据与注入完全一致，差异只来自"是否利用顺序信息"。

产出（`GMCM_T17_OUT`）：metrics.json / history.csv / valid_pred.npz / a3_pred.csv
运行：GMCM_T22_MODE=corn GMCM_SEED=42 python code/q2/t22_corn.py
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t7_finetune_text as T7  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t8_finetune_mm import amp_context, batch_mm, build_arrays  # noqa: E402
from t17_variant_gpu import MultiModalFTX, encode_text, predict_mm_prob  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t22_corn")

MODE = os.environ.get("GMCM_T22_MODE", "corn")          # corn | ce
PRIOR_TAU = float(os.environ.get("GMCM_T21_PRIOR_TAU", "0.25"))
CORAL_REG = float(os.environ.get("GMCM_T22_CORAL_REG", "0.0"))   # 可选：CORAL 式权重共享正则
VALID_N = int(os.environ.get("GMCM_T17_VALID_N", "0"))
OUT_DIR = Path(os.environ.get("GMCM_T17_OUT", str(C.OUT_DIR / "t22_results")))
N_ORD = C.N_CLASSES - 1          # 条件二分类任务数（K-1 = 2）


# ---------------------------------------------------------------- CORN 损失与解码
def corn_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CORN 条件训练集损失：第 k 个 logit 只在 y>k-1 的样本上训练（条件概率链式法则）。

    logits (B, K-1)，target (B,) ∈ {0..K-1}。返回各任务二分类 BCE 的均值。
    """
    total = logits.new_zeros(())
    n_tasks = 0
    for k in range(N_ORD):
        mask = target >= (k + 1)                       # 条件集：y > k
        if bool(mask.any()):
            total = total + F.binary_cross_entropy_with_logits(
                logits[mask, k], torch.ones(int(mask.sum()), device=logits.device))
        mask_neg = target <= k
        if bool(mask_neg.any()):
            total = total + F.binary_cross_entropy_with_logits(
                logits[mask_neg, k], torch.zeros(int(mask_neg.sum()), device=logits.device))
        n_tasks += 1
    return total / max(n_tasks, 1)


def corn_probs(logits: torch.Tensor) -> torch.Tensor:
    """条件概率 → 无条件三分类分布：p(y=0)=1-P(y>0)，p(y=1)=P(y>0)-P(y>1)，p(y=2)=P(y>1)。"""
    p_gt = torch.sigmoid(logits)                       # (B, K-1) 单调链 P(y>k)
    p2 = p_gt[:, 1]
    p1 = (p_gt[:, 0] - p_gt[:, 1]).clamp(min=0.0)
    p0 = (1.0 - p_gt[:, 0]).clamp(min=0.0)
    probs = torch.stack([p0, p1, p2], dim=-1)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class CornHead(nn.Module):
    """在 MAT 融合表示上加秩一致序数头（K-1 个 logits）+ 原回归头。"""

    def __init__(self, model: MultiModalFTX) -> None:
        super().__init__()
        self.base = model
        d = C.D_MODEL
        self.ord = nn.Linear(d, N_ORD)

    def forward(self, input_ids: torch.Tensor, attn: torch.Tensor,
                feats: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                text: torch.Tensor | None = None) -> Dict[str, Any]:
        out = self.base(input_ids, attn, feats, masks, text=text)
        pooled, gate = out["pooled"], out["gate"]
        fused = (pooled * gate.unsqueeze(-1)).sum(dim=1)          # 与 MAT 内部融合口径一致
        out["ord"] = self.ord(fused)
        return out


# ---------------------------------------------------------------- 训练
def train_one_epoch(head: CornHead, opt: torch.optim.Optimizer,
                    sched: torch.optim.lr_scheduler.LambdaLR, arrays: Dict[str, Any],
                    idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                    dev: torch.device, batch_size: int) -> float:
    head.train()
    perm = rng.permutation(idx)
    total, nb = 0.0, 0
    for i in range(0, len(perm), batch_size):
        b = perm[i:i + batch_size]
        audio = arrays["audio"][b].copy()
        vision = arrays["vision"][b].copy()
        masks = {m: arrays["masks"][m][b].copy() for m in C.MODALITIES}
        for j in range(len(b)):
            if rng.random() < C.MISS_AUG_PROB:
                M.inject_missing(audio[j], vision[j], masks["audio"][j], masks["vision"][j],
                                 rng, inj["n_seg_mean"], inj["seg_len_mean"])
        view = {"input_ids": arrays["input_ids"][b], "attn": arrays["attn"][b],
                "audio": audio, "vision": vision, "masks": masks}
        input_ids, attn, feats, mk = batch_mm(view, np.arange(len(b)), dev)
        reg_t = torch.as_tensor(arrays["reg"][b], device=dev)
        cls_t = torch.as_tensor(arrays["cls"][b], device=dev)
        with amp_context():
            out = head(input_ids, attn, feats, mk)
            if MODE == "corn":
                cls_part = corn_loss(out["ord"].float(), cls_t)
            else:
                cls_part = F.cross_entropy(out["cls"], cls_t)     # 对照：无序 CE
            loss = C.LAMBDA_REG * F.l1_loss(out["reg"].float(), reg_t) + C.LAMBDA_CLS * cls_part
            if CORAL_REG > 0 and MODE == "corn":                  # 可选：CORAL 式权重共享（此处恒 0）
                loss = loss + CORAL_REG * out["ord"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), C.MM_FT_GRAD_CLIP)
        opt.step()
        sched.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def predict_head(head: CornHead, arrays: Dict[str, Any], text: np.ndarray | None = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (三分类概率, 回归值)。corn 模式下概率由条件链解出，ce 模式用 softmax。"""
    head.eval()
    dev = torch.device(C.DEVICE)
    probs: List[np.ndarray] = []
    regs: List[np.ndarray] = []
    n = int(arrays["input_ids"].shape[0])
    with torch.no_grad():
        for i in range(0, n, C.MM_FT_EVAL_BATCH):
            b = np.arange(i, min(i + C.MM_FT_EVAL_BATCH, n))
            input_ids, attn, feats, mk = batch_mm(arrays, b, dev)
            t = None if text is None else torch.as_tensor(np.ascontiguousarray(text[b]), device=dev)
            with amp_context():
                out = head(input_ids, attn, feats, mk, text=t)
            p = corn_probs(out["ord"].float()) if MODE == "corn" else F.softmax(out["cls"].float(), -1)
            probs.append(p.detach().to("cpu").numpy())
            regs.append(out["reg"].float().detach().to("cpu").numpy())
    return np.concatenate(probs), np.concatenate(regs)


def evaluate(head: CornHead, valid: Dict[str, Any], prior: np.ndarray) -> Dict[str, float]:
    text = encode_text(head.base, valid["input_ids"], valid["attn"])
    prob, reg = predict_head(head, valid, text)
    return S.compute_metrics(reg, prob.argmax(1), valid["reg"], valid["cls"])


def train_head(head: CornHead, arrays: Dict[str, Any], valid: Dict[str, Any],
               inj: Dict[str, float], prior: np.ndarray) -> Dict[str, Any]:
    dev = torch.device(C.DEVICE)
    head = head.to(dev)
    bert_ids = {id(p) for p in head.base.bert.parameters()}
    bert = [p for p in head.parameters() if id(p) in bert_ids and p.requires_grad]
    other = [p for p in head.parameters() if id(p) not in bert_ids and p.requires_grad]
    groups = [{"params": other, "lr": C.MM_FT_LR_HEAD}]
    if bert:
        groups.append({"params": bert, "lr": C.FT_LR})
    opt = torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)
    n = int(arrays["input_ids"].shape[0])
    rng = np.random.default_rng(C.SEED)
    steps = math.ceil(n / C.MM_FT_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: T7.lr_lambda(s, steps * C.MM_FT_EPOCHS))
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = {k: v.detach().to("cpu").clone() for k, v in head.state_dict().items()}
    history: List[Dict[str, Any]] = []
    patience = C.MM_FT_PATIENCE
    for ep in range(1, C.MM_FT_EPOCHS + 1):
        t0 = time.time()
        loss = train_one_epoch(head, opt, sched, arrays, np.arange(n), inj, rng, dev, C.MM_FT_BATCH)
        met = evaluate(head, valid, prior)
        el = round(time.time() - t0, 1)
        history.append({"epoch": ep, "train_loss": round(loss, 4),
                        "valid_acc": round(met["acc"], 4), "valid_f1_macro": round(met["f1_macro"], 4),
                        "valid_f1_weighted": round(met["f1_weighted"], 4),
                        "valid_mae": round(met["mae"], 4), "valid_pearson": round(met["pearson"], 4),
                        "seconds": el})
        logger.info("epoch %d/%d loss=%.4f acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f | %.1fs",
                    ep, C.MM_FT_EPOCHS, loss, met["acc"], met["f1_macro"], met["f1_weighted"],
                    met["mae"], met["pearson"], el)
        if met["acc"] > best["acc"]:
            best = {**{k: met[k] for k in ("acc", "f1_macro", "f1_weighted", "mae", "pearson")},
                    "epoch": ep}
            best_state = {k: v.detach().to("cpu").clone() for k, v in head.state_dict().items()}
            patience = C.MM_FT_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                logger.info("早停（最优第 %d 轮）", best["epoch"])
                break
    head.load_state_dict(best_state)
    return {"history": history, "best": best,
            "total_seconds": round(sum(h["seconds"] for h in history), 1)}


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("设备=%s 模式=%s 种子=%d", C.DEVICE, MODE, C.SEED)
    a2 = load_a2()
    tr = build_arrays(a2["train"], n=C.MM_FT_TRAIN_N)
    va = build_arrays(a2["valid"], n=VALID_N)
    full = a2_split_to_arrays(a2["train"])
    a3 = load_a3_aligned()
    inj = M.calibrate_injection(M.baseline_stats(full["audio"], full["vision"]), M.summarize_a3(a3))
    prior = np.bincount(full["cls"], minlength=C.N_CLASSES).astype(np.float64)
    prior = prior / prior.sum()

    head = CornHead(MultiModalFTX(C.BERT_DIR)).to(torch.device(C.DEVICE))
    metrics: Dict[str, Any] = {"mode": MODE, "seed": C.SEED, "device": C.DEVICE,
                               "prior_tau": PRIOR_TAU, "n_ord_tasks": N_ORD,
                               "injection_params": inj, "train_prior": [round(float(p), 4) for p in prior],
                               "data": {"train": int(tr["input_ids"].shape[0]),
                                        "valid": int(va["input_ids"].shape[0])}}
    trained = train_head(head, tr, va, inj, prior)
    metrics["train"] = trained
    pd.DataFrame(trained["history"]).to_csv(OUT_DIR / "history.csv", index=False, encoding="utf-8-sig")

    text = encode_text(head.base, va["input_ids"], va["attn"])
    prob, reg = predict_head(head, va, text)
    metrics["valid_argmax"] = {k: round(v, 4) for k, v in
                               S.compute_metrics(reg, prob.argmax(1), va["reg"], va["cls"]).items()}
    adj = (prob / np.power(prior, PRIOR_TAU)[None, :]).argmax(1)
    metrics["valid_prior_adjusted"] = {k: round(v, 4) for k, v in
                                       S.compute_metrics(reg, adj, va["reg"], va["cls"]).items()}
    logger.info("argmax   : acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f",
                metrics["valid_argmax"]["acc"], metrics["valid_argmax"]["f1_macro"],
                metrics["valid_argmax"]["f1_weighted"], metrics["valid_argmax"]["mae"],
                metrics["valid_argmax"]["pearson"])
    logger.info("先验校正 : acc=%.4f 宏F1=%.4f 加权F1=%.4f",
                metrics["valid_prior_adjusted"]["acc"], metrics["valid_prior_adjusted"]["f1_macro"],
                metrics["valid_prior_adjusted"]["f1_weighted"])
    np.savez_compressed(OUT_DIR / "valid_pred.npz", reg=reg, cls_prob=prob,
                        cls_true=va["cls"], reg_true=va["reg"], ids=va["ids"])
    tb = np.stack([it["text_bert"] for it in a3])
    a3_view = {"input_ids": tb[:, 0, :], "attn": tb[:, 1, :],
               "audio": np.stack([it["audio"] for it in a3]),
               "vision": np.stack([it["vision"] for it in a3]),
               "masks": {"text": tb[:, 1, :].astype(bool),
                         "audio": M.signal_mask(np.stack([it["audio"] for it in a3])),
                         "vision": M.signal_mask(np.stack([it["vision"] for it in a3]))}}
    p3, r3 = predict_head(head, a3_view)
    np.savez_compressed(OUT_DIR / "a3_pred.npz", reg=r3, cls_prob=p3,
                        ids=np.array([it["id"] for it in a3]))
    pd.DataFrame({"id": [it["id"] for it in a3],
                  "pred_polarity": [C.CLASS_NAMES[c] for c in p3.argmax(1)],
                  "pred_score": np.round(r3, 4)}).to_csv(OUT_DIR / "a3_pred.csv",
                                                         index=False, encoding="utf-8-sig")
    metrics["total_seconds"] = round(time.time() - t_start, 1)
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("完成 %.1fs → %s", metrics["total_seconds"], OUT_DIR / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
