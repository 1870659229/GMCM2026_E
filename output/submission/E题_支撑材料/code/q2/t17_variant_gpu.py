"""Q2-T17 变体实验：在 t8 多模态联合微调之上验证三种涨分手法（云端 GPU 档）。

变体（环境变量 `GMCM_VARIANT` 选择，四选一）：
  base          与 t8 完全一致的对照组（开关全关时应逐位复现 t8 同种子结果）
  selfmm        Self-MM 式单模态辅助头（thuiar/Self-MM, AAAI 2021）：
                逐模态编码器输出 h[m] 经掩码池化后接单模态 reg/cls 头，
                用主任务预测值（detach）作伪标签，λ_uni 加权加入总损失
  dlfr          EMT-DLFR 式跨模态特征重建（sunlicai/EMT-DLFR, TAC 2023 简化版）：
                位置级解码器以三模态编码器输出为输入，重建被注入缺失位置
                的原始音/视觉特征（按训练集逐维 std 标准化，L1 损失）
  selfmm_dlfr   两者同时开启

训练技巧（默认关，环境变量开启）：
  GMCM_SCHED=cosine           余弦退火 + warmup（默认沿用 t7 线性衰减）
  GMCM_LABEL_SMOOTH=0.05      分类 CE 标签平滑

与 t8 的差异边界（保证可比）：
  - 数据管线 / 注入函数 / 早停口径（完整输入 Acc）/ 优化器分组 逐项复用 t8；
  - 变体模块只在开关开启时创建，base 档参数初始化序列与 t8 一致；
  - 缺失注入只改 MAT 侧掩码与音/视觉特征，BERT 输入恒为原始 attention_mask。

产出（默认写入 `GMCM_T17_OUT`/`<variant>_s<seed>/`，即 `C.T17_OUT_DIR/{GMCM_VARIANT}_s{GMCM_SEED}/`；
根目录由 `GMCM_T17_OUT` 覆盖，默认 output/q2/t17_results_12s）：
  metrics.json / history.csv / valid_pred.npz（reg+cls_prob，供种子集成）/ a3_pred.npz / a3_pred.csv

运行（每个 run 一次，GPU）：
  GMCM_VARIANT=selfmm GMCM_SEED=42 python code/q2/t17_variant_gpu.py
  GMCM_VARIANT=selfmm GMCM_MM_FT_TRAIN_N=48 GMCM_T17_VALID_N=64 \\
      GMCM_MM_FT_EPOCHS=1 GMCM_MM_FT_ABLATION=0 python code/q2/t17_variant_gpu.py
                                                        # 本机 CPU smoke 验证（写 <root>/selfmm_s42/）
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
import t5_full as T5  # noqa: E402
import t7_finetune_text as T7  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402
from t8_finetune_mm import (  # noqa: E402
    MM_MODALITIES, MultiModalFT, amp_context, batch_mm, build_arrays,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t17_variant_gpu")

VARIANT = os.environ.get("GMCM_VARIANT", "base")
VALID_VARIANTS = ("base", "selfmm", "dlfr", "selfmm_dlfr")
USE_UNI = VARIANT in ("selfmm", "selfmm_dlfr")
USE_RECON = VARIANT in ("dlfr", "selfmm_dlfr")

UNI_LAMBDA = float(os.environ.get("GMCM_UNI_LAMBDA", "0.3"))
RECON_LAMBDA = float(os.environ.get("GMCM_RECON_LAMBDA", "0.2"))
LABEL_SMOOTH = float(os.environ.get("GMCM_LABEL_SMOOTH", "0.0"))
SCHED = os.environ.get("GMCM_SCHED", "linear")
VALID_N = int(os.environ.get("GMCM_T17_VALID_N", "0"))   # >0 时截断验证集（smoke 用）
SAVE_PRED = int(os.environ.get("GMCM_T17_SAVE_PRED", "1"))

OUT_DIR = Path(os.environ.get("GMCM_T17_OUT", str(C.T17_OUT_DIR / f"{VARIANT}_s{C.SEED}")))
METRICS_JSON = OUT_DIR / "metrics.json"
HISTORY_CSV = OUT_DIR / "history.csv"
VALID_PRED_NPZ = OUT_DIR / "valid_pred.npz"
A3_PRED_CSV = OUT_DIR / "a3_pred.csv"


class MultiModalFTX(MultiModalFT):
    """t8 模型 + 可选变体模块（单模态辅助头 / 跨模态重建解码器）。

    编码器输出 h[m] 通过 forward hook 捕获（不改 `t2_mat.MAT`，Q3 归因零影响）：
    - selfmm：h[m] 掩码池化 → 单模态 reg/cls 头（真正的"融合前"单模态表示）；
    - dlfr：recon[m] = MLP(cat(h[另两模态], h[m])) 逐位置重建原始特征
      （aligned_50 三模态位置对齐，位置级重建无需跨位置对齐模块）。
    """

    def __init__(self, bert_dir: Path, use_uni: bool = False, use_recon: bool = False) -> None:
        super().__init__(bert_dir)
        self.use_uni = use_uni
        self.use_recon = use_recon
        self._enc_out: Dict[str, torch.Tensor] = {}
        d_in = {"text": C.D_TEXT, "audio": C.D_AUDIO, "vision": C.D_VISION}
        if use_uni:
            self.uni_reg = nn.ModuleList([
                nn.Sequential(nn.Linear(C.D_MODEL, C.D_MODEL), nn.GELU(),
                              nn.Linear(C.D_MODEL, 1)) for _ in range(3)])
            self.uni_cls = nn.ModuleList([
                nn.Linear(C.D_MODEL, C.N_CLASSES) for _ in range(3)])
        if use_recon:
            self.recon = nn.ModuleDict({
                m: nn.Sequential(nn.Linear(3 * C.D_MODEL, 2 * C.D_MODEL), nn.GELU(),
                                 nn.Linear(2 * C.D_MODEL, d_in[m]))
                for m in ("audio", "vision")})

    def forward(self, input_ids: torch.Tensor, attn: torch.Tensor,
                feats: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                text: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        need_hook = self.use_uni or self.use_recon
        handles: List[Any] = []
        if need_hook:
            for m in C.MODALITIES:
                handles.append(self.mat.encoders[m].register_forward_hook(
                    lambda _mod, _inp, out, _m=m: self._enc_out.__setitem__(_m, out)))
        try:
            out = super().forward(input_ids, attn, feats, masks, text=text)
        finally:
            for h in handles:
                h.remove()
        if self.use_uni:
            out["h"] = dict(self._enc_out)
        if self.use_recon:
            out["h"] = dict(self._enc_out)
        return out

    def uni_losses(self, h: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                   pseudo_reg: torch.Tensor, pseudo_cls: torch.Tensor) -> torch.Tensor:
        """Self-MM 式辅助损失：伪标签为主任务预测（已 detach），逐模态 reg+cls 取均值。"""
        losses: List[torch.Tensor] = []
        for i, m in enumerate(C.MODALITIES):
            v = masks[m].unsqueeze(-1).to(h[m].dtype)
            cnt = v.sum(dim=1).clamp(min=1.0)
            pooled = (h[m] * v).sum(dim=1) / cnt
            r = self.uni_reg[i](pooled).squeeze(-1)
            c = self.uni_cls[i](pooled)
            losses.append(F.l1_loss(r, pseudo_reg) + F.cross_entropy(c, pseudo_cls))
        return sum(losses) / len(losses)

    def recon_losses(self, h: Dict[str, torch.Tensor], masks_now: Dict[str, torch.Tensor],
                     masks_orig: Dict[str, torch.Tensor],
                     targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """DLFR 简化版（低层重建）：仅在被注入缺失、原始有信号的位置计算 L1。

        targets 为按训练集逐维 std 标准化后的原始特征（无量纲）。
        """
        order = {m: i for i, m in enumerate(C.MODALITIES)}
        losses: List[torch.Tensor] = []
        for m in ("audio", "vision"):
            others = [o for o in C.MODALITIES if o != m]
            cat_in = torch.cat([h[others[0]], h[others[1]], h[m]], dim=-1)
            pred = self.recon[m](cat_in)                       # (B,50,D_m)
            miss = (~masks_now[m].bool()) & masks_orig[m].bool()
            if not bool(miss.any()):
                continue
            losses.append((pred - targets[m]).abs()[miss].mean())
        if not losses:
            return torch.zeros((), device=h["text"].device)
        return sum(losses) / len(losses)


def make_optimizer_x(model: MultiModalFTX) -> torch.optim.Optimizer:
    """三组学习率：BERT 微调 / MAT 主干 / 变体新增模块（后者用主干学习率同组即可）。"""
    bert_ids = {id(p) for p in model.bert.parameters()}
    enc = [p for p in model.parameters() if id(p) in bert_ids]
    head = [p for p in model.parameters() if id(p) not in bert_ids]
    return torch.optim.AdamW([
        {"params": enc, "lr": C.FT_LR},
        {"params": head, "lr": C.MM_FT_LR_HEAD},
    ], weight_decay=C.WEIGHT_DECAY)


def lr_lambda_x(step: int, total_steps: int) -> float:
    """linear（t7 原口径）或 cosine（warmup 比例不变）。"""
    warm = max(1, int(C.FT_WARMUP_RATIO * total_steps))
    if step < warm:
        return step / warm
    prog = (step - warm) / max(1, total_steps - warm)
    if SCHED == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return max(0.0, 1.0 - prog)   # 与 T7.lr_lambda 一致


def train_one_epoch_x(model: MultiModalFTX, opt: torch.optim.Optimizer,
                      sched: torch.optim.lr_scheduler.LambdaLR, arrays: Dict[str, Any],
                      idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                      dev: torch.device, batch_size: int,
                      miss_prob: float = C.MISS_AUG_PROB) -> float:
    """t8 训练单轮 + 变体损失项。开关全关时与 t8.train_one_epoch_mm 数学等价。"""
    model.train()
    perm = rng.permutation(idx)
    total, nb = 0.0, 0
    for i in range(0, len(perm), batch_size):
        b = perm[i:i + batch_size]
        audio = arrays["audio"][b].copy()
        vision = arrays["vision"][b].copy()
        masks = {m: arrays["masks"][m][b].copy() for m in C.MODALITIES}
        for j in range(len(b)):
            if rng.random() < miss_prob:
                M.inject_missing(audio[j], vision[j], masks["audio"][j], masks["vision"][j],
                                 rng, inj["n_seg_mean"], inj["seg_len_mean"])
        view = {"input_ids": arrays["input_ids"][b], "attn": arrays["attn"][b],
                "audio": audio, "vision": vision, "masks": masks}
        input_ids, attn, feats, mk = batch_mm(view, np.arange(len(b)), dev)
        with amp_context():
            out = model(input_ids, attn, feats, mk)
            reg_t = torch.as_tensor(arrays["reg"][b], device=dev)
            cls_t = torch.as_tensor(arrays["cls"][b], device=dev)
            loss = (C.LAMBDA_REG * F.l1_loss(out["reg"].float(), reg_t)
                    + C.LAMBDA_CLS * F.cross_entropy(out["cls"], cls_t,
                                                     label_smoothing=LABEL_SMOOTH))
            if USE_UNI:
                loss = loss + UNI_LAMBDA * model.uni_losses(
                    out["h"], mk, out["reg"].float().detach(), out["cls"].argmax(-1).detach())
            if USE_RECON:
                loss = loss + RECON_LAMBDA * model.recon_losses(
                    out["h"], mk,
                    {m: torch.as_tensor(arrays["masks"][m][b], device=dev) for m in C.MODALITIES},
                    {m: torch.as_tensor(np.ascontiguousarray(arrays[f"{m}_std"][b]), device=dev)
                     for m in ("audio", "vision")})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), C.MM_FT_GRAD_CLIP)
        opt.step()
        sched.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def train_x(model: MultiModalFTX, arrays: Dict[str, Any], valid: Dict[str, Any],
            inj: Dict[str, float], epochs: int = C.MM_FT_EPOCHS) -> Dict[str, Any]:
    """主循环：逐轮验证（完整输入）→ 按 Acc 早停 + 最优权重回滚（与 t8 口径一致）。"""
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = make_optimizer_x(model)
    n = int(arrays["input_ids"].shape[0])
    idx = np.arange(n)
    rng = np.random.default_rng(C.SEED)
    steps_per_epoch = math.ceil(n / C.MM_FT_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda_x(s, steps_per_epoch * epochs))
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = _cpu_state(model)
    history: List[Dict[str, Any]] = []
    patience = C.MM_FT_PATIENCE
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch_x(model, opt, sched, arrays, idx, inj, rng, dev, C.MM_FT_BATCH)
        vtext = encode_text(model, valid["input_ids"], valid["attn"])
        met = eval_mm(model, valid, vtext, 0.0, ())
        elapsed = round(time.time() - t0, 1)
        history.append({
            "epoch": ep, "train_loss": round(loss, 4),
            "lr_bert": round(opt.param_groups[0]["lr"], 8),
            "valid_acc": round(met["acc"], 4), "valid_f1_macro": round(met["f1_macro"], 4),
            "valid_f1_weighted": round(met["f1_weighted"], 4),
            "valid_mae": round(met["mae"], 4), "valid_pearson": round(met["pearson"], 4),
            "seconds": elapsed,
        })
        logger.info("epoch %d/%d loss=%.4f | valid acc=%.4f 宏F1=%.4f 加权F1=%.4f "
                    "mae=%.4f pearson=%.4f | %.1fs", ep, epochs, loss, met["acc"],
                    met["f1_macro"], met["f1_weighted"], met["mae"], met["pearson"], elapsed)
        if met["acc"] > best["acc"]:
            best = {"acc": met["acc"], "f1_macro": met["f1_macro"],
                    "f1_weighted": met["f1_weighted"], "mae": met["mae"],
                    "pearson": met["pearson"], "epoch": ep}
            best_state = _cpu_state(model)
            patience = C.MM_FT_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                logger.info("早停：第 %d 轮起连续 %d 轮无提升（最优在第 %d 轮）",
                            ep, C.MM_FT_PATIENCE, best["epoch"])
                break
    model.load_state_dict(best_state)
    return {"history": history, "best": best,
            "total_seconds": round(sum(h["seconds"] for h in history), 1)}


def _cpu_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


def encode_text(model: MultiModalFTX, input_ids: np.ndarray, attn: np.ndarray,
                batch_size: int = C.MM_FT_EVAL_BATCH) -> np.ndarray:
    """批量预计算文本塔表示（评估期复用，同 t8 口径）。"""
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    model.eval()
    outs: List[np.ndarray] = []
    n = int(input_ids.shape[0])
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = np.arange(i, min(i + batch_size, n))
            ids = torch.as_tensor(np.ascontiguousarray(input_ids[b]), dtype=torch.long, device=dev)
            at = torch.as_tensor(np.ascontiguousarray(attn[b]), dtype=torch.long, device=dev)
            with amp_context():
                h = model.encode_text(ids, at)
            outs.append(h.float().detach().to("cpu").numpy())
    return np.concatenate(outs, axis=0)


def predict_mm_prob(model: MultiModalFTX, arrays: Dict[str, Any],
                    text: Optional[np.ndarray] = None,
                    batch_size: int = C.MM_FT_EVAL_BATCH) -> Dict[str, np.ndarray]:
    """批量推理，返回回归值 + 三分类概率（种子集成需要软概率而非 argmax）。"""
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    model.eval()
    regs, probs = [], []
    n = int(arrays["input_ids"].shape[0])
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = np.arange(i, min(i + batch_size, n))
            input_ids, attn, feats, mk = batch_mm(arrays, b, dev)
            t = None if text is None else torch.as_tensor(
                np.ascontiguousarray(text[b]), device=dev)
            with amp_context():
                out = model(input_ids, attn, feats, mk, text=t)
            regs.append(out["reg"].float().detach().to("cpu").numpy())
            probs.append(F.softmax(out["cls"].float(), dim=-1).detach().to("cpu").numpy())
    return {"reg": np.concatenate(regs), "cls_prob": np.concatenate(probs)}


def eval_mm(model: MultiModalFTX, valid: Dict[str, Any], text: np.ndarray,
            frac: float, mods: Tuple[int, ...], span: str = "random") -> Dict[str, float]:
    """验证集受控注入评估（与 t5_full.eval_injected 同种子同口径）。"""
    rng = np.random.default_rng(C.SEED + T5.EVAL_SEED_OFFSET)
    audio = valid["audio"].copy()
    vision = valid["vision"].copy()
    masks = {k: valid["masks"][k].copy() for k in C.MODALITIES}
    if frac > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j],
                              {k: masks[k][j] for k in C.MODALITIES}, rng, frac, mods, span=span)
    view = {"input_ids": valid["input_ids"], "attn": valid["attn"],
            "audio": audio, "vision": vision, "masks": masks}
    pred = predict_mm_prob(model, view, text=text)
    cls = pred["cls_prob"].argmax(axis=-1)
    return S.compute_metrics(pred["reg"], cls, valid["reg"], valid["cls"])


def add_feat_std(arrays: Dict[str, Any]) -> None:
    """训练集逐维 std（train-only 统计，无泄漏），供重建目标标准化。"""
    for m in ("audio", "vision"):
        std = arrays[m].reshape(-1, arrays[m].shape[-1]).std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        arrays[f"{m}_std"] = (arrays[m] / std).astype(np.float32)


def main() -> int:
    if VARIANT not in VALID_VARIANTS:
        logger.error("GMCM_VARIANT=%s 非法，可选 %s", VARIANT, VALID_VARIANTS)
        return 1
    t_start = time.time()
    S.set_seed(C.SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("设备=%s 变体=%s 种子=%d uni=%.2f recon=%.2f sched=%s ls=%.2f",
                C.DEVICE, VARIANT, C.SEED, UNI_LAMBDA, RECON_LAMBDA, SCHED, LABEL_SMOOTH)
    metrics: Dict[str, Any] = {
        "variant": VARIANT, "seed": C.SEED, "device": C.DEVICE,
        "uni_lambda": UNI_LAMBDA, "recon_lambda": RECON_LAMBDA,
        "sched": SCHED, "label_smooth": LABEL_SMOOTH,
        "epochs_max": C.MM_FT_EPOCHS, "patience": C.MM_FT_PATIENCE,
        "batch": C.MM_FT_BATCH, "lr_bert": C.FT_LR, "lr_head": C.MM_FT_LR_HEAD,
    }

    a2 = load_a2()
    tr = build_arrays(a2["train"], n=C.MM_FT_TRAIN_N)
    va = build_arrays(a2["valid"])
    if VALID_N > 0:
        va = build_arrays(a2["valid"], n=VALID_N)
        logger.warning("GMCM_T17_VALID_N=%d 生效（smoke 验证用）", VALID_N)
    add_feat_std(tr)   # 重建目标标准化（只依赖 train，valid 不需要）
    metrics["data"] = {"train": int(tr["input_ids"].shape[0]),
                       "valid": int(va["input_ids"].shape[0])}
    logger.info("数据加载: train=%d valid=%d", metrics["data"]["train"], metrics["data"]["valid"])

    full = a2_split_to_arrays(a2["train"])
    base = M.baseline_stats(full["audio"], full["vision"])
    a3 = load_a3_aligned()
    inj = M.calibrate_injection(base, M.summarize_a3(a3))
    metrics["injection_params"] = inj

    model = MultiModalFTX(C.BERT_DIR, use_uni=USE_UNI, use_recon=USE_RECON)
    metrics["params_total"] = count_params(model)
    logger.info("参数量: %.1fM", metrics["params_total"] / 1e6)
    trained = train_x(model, tr, va, inj)
    metrics["train"] = trained
    pd.DataFrame(trained["history"]).to_csv(HISTORY_CSV, index=False, encoding="utf-8-sig")
    logger.info("最优: 第 %d 轮 acc=%.4f mae=%.4f pearson=%.4f",
                trained["best"]["epoch"], trained["best"]["acc"],
                trained["best"]["mae"], trained["best"]["pearson"])

    if SAVE_PRED:
        # 验证集预测（完整输入，最优权重）：种子集成的原料
        vtext = encode_text(model, va["input_ids"], va["attn"])
        pv = predict_mm_prob(model, va, text=vtext)
        np.savez_compressed(VALID_PRED_NPZ, reg=pv["reg"], cls_prob=pv["cls_prob"],
                            cls_true=va["cls"], reg_true=va["reg"], ids=va["ids"])
        # 附件3 预测
        tb = np.stack([it["text_bert"] for it in a3])
        view = {"input_ids": tb[:, 0, :], "attn": tb[:, 1, :],
                "audio": np.stack([it["audio"] for it in a3]),
                "vision": np.stack([it["vision"] for it in a3]),
                "masks": {"text": tb[:, 1, :].astype(bool),
                          "audio": M.signal_mask(np.stack([it["audio"] for it in a3])),
                          "vision": M.signal_mask(np.stack([it["vision"] for it in a3]))}}
        pa = predict_mm_prob(model, view)
        np.savez_compressed(OUT_DIR / "a3_pred.npz", reg=pa["reg"], cls_prob=pa["cls_prob"],
                            ids=np.array([it["id"] for it in a3]))
        pd.DataFrame({"id": [it["id"] for it in a3],
                      "pred_polarity": [C.CLASS_NAMES[c] for c in pa["cls_prob"].argmax(-1)],
                      "pred_score": np.round(pa["reg"], 4)}).to_csv(
            A3_PRED_CSV, index=False, encoding="utf-8-sig")
        logger.info("预测已保存: valid_pred.npz / a3_pred.npz / a3_pred.csv")

    metrics["total_seconds"] = round(time.time() - t_start, 1)
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
    logger.info("完成，总耗时 %.1fs → %s", metrics["total_seconds"], METRICS_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
