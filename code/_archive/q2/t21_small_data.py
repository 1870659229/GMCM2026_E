"""Q2-T21 小样本适配方法（由数据结构推出，见 t20 探查结论）。

数据结构的四个事实（`output/q2/t20_datastructure.json`）：
  1. 类别分布 train = Neg 28.5% / Neu 22.3% / Pos 49.2%，valid 近似同分布 → 中度不平衡；
  2. 逐模态线性探针 Corr：**text 0.547 / vision 0.179 / audio 0.079**
     → 文本是唯一强信号源，音视频接近噪声（与 t6 探针、32 组消融结论一致）；
  3. 有效位置仅约一半（text 24.7/50、audio 22.6、vision 21.4），即**约 55% 的位置天然为零**
     → "缺失"是常态而非异常；vision 另有 110/3395 条（3.2%）整模态全零；
  4. 训练样本 3395 条，而文本塔 BERT 有 109.5M 参数 → 参数/样本比 3.2 万:1，**容量过剩**。

据此选择四个方法（各只改一处，保持可比）：
  lora    文本塔改为低秩适配（r=8, alpha=16，只训 q/v 的 A/B 矩阵，BERT 主体冻结）
          —— 直接针对结构事实 4；可训参数从 109.5M 降到约 0.6M
  rdrop   同输入两次 dropout 前向，分类分布双向 KL 一致性约束（lambda=0.5）
          —— 针对小样本过拟合，标准正则
  ema     参数指数滑动平均（decay=0.999），评估用 EMA 权重
          —— 降低后期噪声权重的影响，几乎零成本
  mixup   融合表示层 mixup（alpha=0.2）：用 MAT 返回的 pooled×gate 复算融合向量，
          对样本对做线性插值后走同一组任务头，标签按同系数混合
          —— 小样本增强；只正则化融合层与任务头（BERT 输入无法插值，已如实说明）

所有变体额外报告"类先验校正决策"（τ=0.25，只用训练集先验，**不碰验证集**）下的指标——
t20 实测该决策在 Acc 几乎不变的前提下把宏 F1 抬 +1.0 pp、加权 F1 +0.7 pp。

产出（`GMCM_T17_OUT`）：metrics.json / history.csv / valid_pred.npz / a3_pred.csv
运行：GMCM_T21_VARIANT=lora GMCM_SEED=42 python code/q2/t21_small_data.py
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from t2_mat import count_params  # noqa: E402
from t8_finetune_mm import amp_context, batch_mm, build_arrays  # noqa: E402
from t17_variant_gpu import MultiModalFTX, encode_text, predict_mm_prob  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t21_small")

VARIANT = os.environ.get("GMCM_T21_VARIANT", "base")
VALID_VARIANTS = ("base", "lora", "rdrop", "ema", "mixup")
LORA_R = int(os.environ.get("GMCM_T21_LORA_R", "8"))
LORA_ALPHA = float(os.environ.get("GMCM_T21_LORA_ALPHA", "16.0"))
RDROP_LAMBDA = float(os.environ.get("GMCM_T21_RDROP_LAMBDA", "0.5"))
EMA_DECAY = float(os.environ.get("GMCM_T21_EMA_DECAY", "0.999"))
MIXUP_ALPHA = float(os.environ.get("GMCM_T21_MIXUP_ALPHA", "0.2"))
PRIOR_TAU = float(os.environ.get("GMCM_T21_PRIOR_TAU", "0.25"))
VALID_N = int(os.environ.get("GMCM_T17_VALID_N", "0"))

OUT_DIR = Path(os.environ.get("GMCM_T17_OUT", str(C.OUT_DIR / "t21_results")))
METRICS_JSON = OUT_DIR / "metrics.json"
HISTORY_CSV = OUT_DIR / "history.csv"
VALID_PRED_NPZ = OUT_DIR / "valid_pred.npz"
A3_PRED_CSV = OUT_DIR / "a3_pred.csv"


# ---------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """冻结原权重的低秩增量：y = W0 x + (alpha/r) * B(A x)，B 零初始化。"""

    def __init__(self, base: nn.Linear, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.a = nn.Parameter(torch.empty(r, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.a.t() @ self.b.t())


def inject_lora(bert: nn.Module, r: int, alpha: float) -> int:
    """把 BERT 每层的注意力 q/v 线性层替换为 LoRA 包装，返回替换层数。"""
    n = 0
    for layer in bert.encoder.layer:
        self_attn = layer.attention.self
        self_attn.query = LoRALinear(self_attn.query, r, alpha)
        self_attn.value = LoRALinear(self_attn.value, r, alpha)
        n += 2
    return n


def freeze_non_lora(bert: nn.Module) -> None:
    """冻结 BERT 中除 LoRA 增量（A/B 矩阵）以外的全部参数。

    必须按**模块类型**判断而非参数名字符串：名字里 ".attention"、".bert" 都包含
    ".a"/".b" 子串，用 `".a" in name` 会导致几乎所有参数都没被冻住（实测漏冻 14.5M）。
    """
    for module in bert.modules():
        if isinstance(module, LoRALinear):
            module.a.requires_grad_(True)
            module.b.requires_grad_(True)
        else:
            for param in module.parameters(recurse=False):
                param.requires_grad_(False)


# ---------------------------------------------------------------- 训练辅助
def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    """BERT 主体（或 LoRA 增量）用微调小学习率，MAT 主干用主干学习率。"""
    bert_ids = {id(p) for p in model.bert.parameters()}
    bert = [p for p in model.parameters() if id(p) in bert_ids and p.requires_grad]
    head = [p for p in model.parameters() if id(p) not in bert_ids and p.requires_grad]
    groups = [{"params": head, "lr": C.MM_FT_LR_HEAD}]
    if bert:
        groups.append({"params": bert, "lr": C.FT_LR})
    return torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)


class EmaKeeper:
    """参数 EMA 影子副本；step() 在每次优化器更新后调用，eval 时临时换入。"""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def step(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                s.copy_(v)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow


def mixup_fused(out: Dict[str, Any], model: MultiModalFTX, rng: np.random.Generator,
                lam_alpha: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在融合表示层做 mixup，返回 (混合后的 reg, cls 输出, 混合系数)。

    用 MAT 返回的 pooled(B,3,D) 与 gate(B,3) 复算融合向量（与 MAT 内部口径一致），
    对样本对插值后走同一组任务头 —— 只影响融合层与任务头（BERT 输入无法插值）。
    """
    pooled, gate = out["pooled"], out["gate"]
    fused = (pooled * gate.unsqueeze(-1)).sum(dim=1)                 # (B,D)
    b = fused.shape[0]
    lam = float(rng.beta(lam_alpha, lam_alpha))
    perm = torch.as_tensor(rng.permutation(b), device=fused.device)
    mixed = lam * fused + (1.0 - lam) * fused[perm]
    lam_t = torch.as_tensor(lam, device=fused.device)
    return model.mat.reg(mixed).squeeze(-1), model.mat.cls(mixed), lam_t, perm


def rd_cls_loss(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """R-Drop 的分类一致性：两向 KL 的平均（对称）。"""
    p_a, p_b = F.log_softmax(logits_a, dim=-1), F.log_softmax(logits_b, dim=-1)
    kl = F.kl_div(p_a, p_b.detach().exp(), reduction="batchmean") + \
        F.kl_div(p_b, p_a.detach().exp(), reduction="batchmean")
    return kl * 0.5


# ---------------------------------------------------------------- 训练
def train_one_epoch(model: MultiModalFTX, opt: torch.optim.Optimizer,
                    sched: torch.optim.lr_scheduler.LambdaLR, arrays: Dict[str, Any],
                    idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                    dev: torch.device, batch_size: int,
                    ema: Optional[EmaKeeper] = None) -> float:
    """单轮训练；按 VARIANT 叠加对应机制（其余路径与 t17 逐字一致）。"""
    model.train()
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
            if VARIANT == "mixup":
                out = model(input_ids, attn, feats, mk)
                # 注意：配对索引必须用独立变量名 —— 叫 perm 会覆盖上面的批次排列 perm，
                # 使下一批 b = perm[i:i+bs] 取到空切片（曾导致 BERT 收到 0 长度 batch）。
                reg_p, cls_p, lam, perm_mix = mixup_fused(out, model, rng, MIXUP_ALPHA)
                loss = (C.LAMBDA_REG * (lam * F.l1_loss(reg_p.float(), reg_t, reduction="none")
                                        + (1 - lam) * F.l1_loss(reg_p.float(), reg_t[perm_mix],
                                                                reduction="none")).mean()
                        + C.LAMBDA_CLS * (lam * F.cross_entropy(cls_p, cls_t)
                                          + (1 - lam) * F.cross_entropy(cls_p, cls_t[perm_mix])))
            elif VARIANT == "rdrop":
                out_a = model(input_ids, attn, feats, mk)
                base_loss = (C.LAMBDA_REG * F.l1_loss(out_a["reg"].float(), reg_t)
                             + C.LAMBDA_CLS * F.cross_entropy(out_a["cls"], cls_t))
                out_b = model(input_ids, attn, feats, mk)      # 第二次前向：dropout 不同
                base_loss = base_loss + (C.LAMBDA_REG * F.l1_loss(out_b["reg"].float(), reg_t)
                                         + C.LAMBDA_CLS * F.cross_entropy(out_b["cls"], cls_t))
                loss = base_loss * 0.5 + RDROP_LAMBDA * rd_cls_loss(out_a["cls"], out_b["cls"])
            else:
                out = model(input_ids, attn, feats, mk)
                loss = (C.LAMBDA_REG * F.l1_loss(out["reg"].float(), reg_t)
                        + C.LAMBDA_CLS * F.cross_entropy(out["cls"], cls_t))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                 C.MM_FT_GRAD_CLIP)
        opt.step()
        sched.step()
        if ema is not None:
            ema.step(model)
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def train_model(model: MultiModalFTX, arrays: Dict[str, Any], valid: Dict[str, Any],
                inj: Dict[str, float], epochs: int = C.MM_FT_EPOCHS) -> Dict[str, Any]:
    """主循环：逐轮验证（完整输入，Acc 早停 + 最优权重回滚）。

    EMA 变体用 EMA 权重做验证与选点（这才是 EMA 的用法）；其余变体用在线权重。
    """
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = make_optimizer(model)
    n = int(arrays["input_ids"].shape[0])
    rng = np.random.default_rng(C.SEED)
    steps_per_epoch = math.ceil(n / C.MM_FT_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: T7.lr_lambda(s, steps_per_epoch * epochs))
    ema = EmaKeeper(model, EMA_DECAY) if VARIANT == "ema" else None
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, Any]] = []
    patience = C.MM_FT_PATIENCE
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, opt, sched, arrays, idx_all(n), inj, rng, dev,
                               C.MM_FT_BATCH, ema)
        eval_sd = ema.state_dict() if ema is not None else None
        met = evaluate(model, valid, eval_sd)
        elapsed = round(time.time() - t0, 1)
        history.append({"epoch": ep, "train_loss": round(loss, 4),
                        "valid_acc": round(met["acc"], 4), "valid_f1_macro": round(met["f1_macro"], 4),
                        "valid_f1_weighted": round(met["f1_weighted"], 4),
                        "valid_mae": round(met["mae"], 4), "valid_pearson": round(met["pearson"], 4),
                        "seconds": elapsed})
        logger.info("epoch %d/%d loss=%.4f acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f | %.1fs",
                    ep, epochs, loss, met["acc"], met["f1_macro"], met["f1_weighted"],
                    met["mae"], met["pearson"], elapsed)
        if met["acc"] > best["acc"]:
            best = {**{k: met[k] for k in ("acc", "f1_macro", "f1_weighted", "mae", "pearson")},
                    "epoch": ep}
            src = eval_sd if eval_sd is not None else model.state_dict()
            best_state = {k: v.detach().to("cpu").clone() for k, v in src.items()}
            patience = C.MM_FT_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                logger.info("早停：第 %d 轮起连续 %d 轮无提升（最优第 %d 轮）",
                            ep, C.MM_FT_PATIENCE, best["epoch"])
                break
    model.load_state_dict(best_state)
    return {"history": history, "best": best,
            "total_seconds": round(sum(h["seconds"] for h in history), 1)}


def idx_all(n: int) -> np.ndarray:
    return np.arange(n)


def evaluate(model: MultiModalFTX, valid: Dict[str, Any],
             state: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
    """完整输入下的验证集评估；state 给定时临时换入（EMA 用）。"""
    text = encode_text(model, valid["input_ids"], valid["attn"])
    backup = None
    if state is not None:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(next(model.parameters()).device) for k, v in state.items()})
    try:
        prob, reg = predict_probs(model, valid, text)
    finally:
        if backup is not None:
            model.load_state_dict(backup)
    return S.compute_metrics(reg, prob.argmax(1), valid["reg"], valid["cls"])


def predict_probs(model: MultiModalFTX, arrays: Dict[str, Any],
                  text: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    pred = predict_mm_prob(model, arrays, text=text)
    return pred["cls_prob"], pred["reg"]


# ---------------------------------------------------------------- 主流程
def main() -> int:
    if VARIANT not in VALID_VARIANTS:
        logger.error("GMCM_T21_VARIANT=%s 非法，可选 %s", VARIANT, VALID_VARIANTS)
        return 1
    t_start = time.time()
    S.set_seed(C.SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("设备=%s 变体=%s 种子=%d", C.DEVICE, VARIANT, C.SEED)

    a2 = load_a2()
    tr = build_arrays(a2["train"], n=C.MM_FT_TRAIN_N)
    va = build_arrays(a2["valid"], n=VALID_N)
    full = a2_split_to_arrays(a2["train"])
    base_stats = M.baseline_stats(full["audio"], full["vision"])
    a3 = load_a3_aligned()
    inj = M.calibrate_injection(base_stats, M.summarize_a3(a3))
    prior = np.bincount(full["cls"], minlength=C.N_CLASSES).astype(np.float64)
    prior = prior / prior.sum()

    model = MultiModalFTX(C.BERT_DIR)
    n_lora = 0
    if VARIANT == "lora":
        n_lora = inject_lora(model.bert, LORA_R, LORA_ALPHA)
        freeze_non_lora(model.bert)
        logger.info("LoRA 生效：替换 %d 个线性层（r=%d, alpha=%.0f）", n_lora, LORA_R, LORA_ALPHA)
    n_train = count_params(model)
    metrics: Dict[str, Any] = {
        "variant": VARIANT, "seed": C.SEED, "device": C.DEVICE,
        "lora_layers": n_lora, "rdrop_lambda": RDROP_LAMBDA, "ema_decay": EMA_DECAY,
        "mixup_alpha": MIXUP_ALPHA, "prior_tau": PRIOR_TAU,
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "params_trainable": n_train, "epochs_max": C.MM_FT_EPOCHS,
        "data": {"train": int(tr["input_ids"].shape[0]), "valid": int(va["input_ids"].shape[0])},
        "injection_params": inj, "train_prior": [round(float(p), 4) for p in prior],
    }
    logger.info("可训参数 %.2fM / 总参数 %.2fM",
                n_train / 1e6, metrics["params_total"] / 1e6)

    trained = train_model(model, tr, va, inj)
    metrics["train"] = trained
    pd.DataFrame(trained["history"]).to_csv(HISTORY_CSV, index=False, encoding="utf-8-sig")

    text = encode_text(model, va["input_ids"], va["attn"])
    prob, reg = predict_probs(model, va, text)
    metrics["valid_argmax"] = {k: round(v, 4) for k, v in
                               S.compute_metrics(reg, prob.argmax(1), va["reg"], va["cls"]).items()}
    adj = (prob / np.power(prior, PRIOR_TAU)[None, :]).argmax(1)
    metrics["valid_prior_adjusted"] = {k: round(v, 4) for k, v in
                                       S.compute_metrics(reg, adj, va["reg"], va["cls"]).items()}
    logger.info("验证集 argmax: acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f",
                metrics["valid_argmax"]["acc"], metrics["valid_argmax"]["f1_macro"],
                metrics["valid_argmax"]["f1_weighted"], metrics["valid_argmax"]["mae"],
                metrics["valid_argmax"]["pearson"])
    logger.info("先验校正 τ=%.2f: acc=%.4f 宏F1=%.4f 加权F1=%.4f",
                PRIOR_TAU, metrics["valid_prior_adjusted"]["acc"],
                metrics["valid_prior_adjusted"]["f1_macro"],
                metrics["valid_prior_adjusted"]["f1_weighted"])

    np.savez_compressed(VALID_PRED_NPZ, reg=reg, cls_prob=prob, cls_true=va["cls"],
                        reg_true=va["reg"], ids=va["ids"])
    tb = np.stack([it["text_bert"] for it in a3])
    a3_view = {"input_ids": tb[:, 0, :], "attn": tb[:, 1, :],
               "audio": np.stack([it["audio"] for it in a3]),
               "vision": np.stack([it["vision"] for it in a3]),
               "masks": {"text": tb[:, 1, :].astype(bool),
                         "audio": M.signal_mask(np.stack([it["audio"] for it in a3])),
                         "vision": M.signal_mask(np.stack([it["vision"] for it in a3]))}}
    p3, r3 = predict_probs(model, a3_view)
    np.savez_compressed(OUT_DIR / "a3_pred.npz", reg=r3, cls_prob=p3,
                        ids=np.array([it["id"] for it in a3]))
    pd.DataFrame({"id": [it["id"] for it in a3],
                  "pred_polarity": [C.CLASS_NAMES[c] for c in p3.argmax(1)],
                  "pred_score": np.round(r3, 4)}).to_csv(A3_PRED_CSV, index=False,
                                                         encoding="utf-8-sig")
    metrics["total_seconds"] = round(time.time() - t_start, 1)
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
    logger.info("完成 %.1fs → %s", metrics["total_seconds"], METRICS_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
