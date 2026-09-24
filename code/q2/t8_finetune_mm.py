"""Q2-T8 多模态联合微调：三模态 + 可训练 BERT 文本塔（云端 GPU 档）。

动机（见 `reports/LITERATURE_BENCHMARK_SURVEY.md`）：
  t7 试点已证明"仅文本塔微调"就使回归 Corr +4.3 pp、MAE −0.033（本机 CPU 实测）；
  文献（MulT / MAG-BERT）中最强配置是"三模态 + 文本塔端到端微调"。本脚本把该结论扩到全模态。

与主干（`t5_full` + `t2_mat.MAT`）的**唯一差别**是 text 特征来源：
  主干用附件2 预计算的冻结 768 维特征；本脚本改由可训练 BERT 现场生成
  last_hidden_state (B,50,768)。编码器 / 缺失嵌入 / 6 路跨模态注意力 / 门控 /
  多任务头逐层复用 MAT，未做任何结构改动 —— 因此 32 组消融矩阵可原样套用，
  两模型严格可比，Q3 归因模块（`t2_attribution.py`）亦可直接换主干重跑。

口径细节：BERT 前向始终用**原始 attention_mask**（真实 padding 掩码），
  缺失注入只修改交给 MAT 的 `masks["text"]`，与主干"特征不变、掩码变"一致。

产出：output/q2/mat_mm_ft.pt、t8_finetune_mm_metrics.json、q2_predictions_mmft.csv、
      output/q2/tables/t8_finetune_mm_history.csv、t8_finetune_mm_ablation.csv

运行：
  python code/q2/t8_finetune_mm.py                      # 全量（建议在 GPU 上）
  GMCM_MM_FT_TRAIN_N=256 GMCM_MM_FT_EPOCHS=1 GMCM_MM_FT_ABLATION=0 \\
      python code/q2/t8_finetune_mm.py                  # 本机 CPU 小规模验证
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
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
import t5_full as T5  # noqa: E402  （复用消融矩阵定义，保证两模型逐条件同口径）
import t7_finetune_text as T7  # noqa: E402  （复用 warmup+线性衰减调度）
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t8_finetune_mm")

# text 分支由 BERT 现场生成，故只有这两个模态需要预提特征
MM_MODALITIES: Tuple[str, ...] = ("audio", "vision")


class MultiModalFT(nn.Module):
    """可训练 BERT 文本塔 + MAT 主干（音频/视觉编码器 + 跨模态融合 + 多任务头）。

    BERT 输出 (B,50,768) 与附件2 的官方 text 特征同形，因此可直接充当 MAT 的
    text 输入 —— 主干无需任何改动，"文本塔可微调"只替换了特征来源。
    """

    def __init__(self, bert_dir: Path) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(str(bert_dir))
        self.mat = MAT()

    def forward(self, input_ids: torch.Tensor, attn: torch.Tensor,
                feats: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                text: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """input_ids/attn 为 BERT 输入；feats 只需 audio/vision。

        text 为 None 时由文本塔现场编码（训练必走此路，梯度需回传 BERT）；
        给定 (B,50,768) 时直接作为文本特征使用（评估期复用预计算表示）。
        """
        hidden = self.encode_text(input_ids, attn) if text is None else text
        merged = dict(feats)
        merged["text"] = hidden
        return self.mat(merged, masks)

    def encode_text(self, input_ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """只跑文本塔，返回 last_hidden_state (B,MAX_POS,D_TEXT)。"""
        return self.bert(input_ids=input_ids, attention_mask=attn).last_hidden_state


def make_optimizer(model: MultiModalFT) -> torch.optim.Optimizer:
    """BERT 用微调小学习率，随机初始化的编码器/融合/门控/头用主干学习率。"""
    bert_ids = {id(p) for p in model.bert.parameters()}
    enc = [p for p in model.parameters() if id(p) in bert_ids]
    head = [p for p in model.parameters() if id(p) not in bert_ids]
    return torch.optim.AdamW([
        {"params": enc, "lr": C.FT_LR},
        {"params": head, "lr": C.MM_FT_LR_HEAD},
    ], weight_decay=C.WEIGHT_DECAY)


def amp_context() -> Any:
    """CUDA 下返回 bf16 autocast 上下文，否则空上下文（CPU 训练不受影响）。"""
    if C.DEVICE == "cuda" and C.MM_FT_AMP:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------- 数据组装
def build_arrays(split: Dict[str, Any], n: int = 0) -> Dict[str, Any]:
    """附件2 split → t8 数组口径：text 侧只保留 BERT 输入 id 与 padding 掩码。

    n>0 时只取前 n 条（本机小规模验证用）；masks 与主干的建模层掩码逐项同构。
    """
    d = a2_split_to_arrays(split)
    tb = d["text_bert"]
    masks = {
        "text": d["text_mask"],
        "audio": M.signal_mask(d["audio"]),
        "vision": M.signal_mask(d["vision"]),
    }
    out: Dict[str, Any] = {
        "input_ids": tb[:, 0, :], "attn": tb[:, 1, :],
        "audio": d["audio"], "vision": d["vision"],
        "cls": d["cls"], "reg": d["reg"], "ids": d["ids"], "masks": masks,
    }
    if n > 0:
        for k in ("input_ids", "attn", "audio", "vision", "cls", "reg"):
            out[k] = out[k][:n]
        out["masks"] = {m: masks[m][:n] for m in C.MODALITIES}
        out["ids"] = out["ids"][:n]
    return out


def batch_mm(arrays: Dict[str, Any], b: np.ndarray, dev: torch.device) -> Tuple[
        torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """按索引组装一个 batch：BERT 输入 + 音频/视觉特征 + 三模态掩码。

    约定：传入的 arrays 各字段长度与 b 等长（调用方先按原始索引切好），
    因此这里用 np.arange(len(b)) 索引，与 `t3_smoke.batch_tensors` 的做法一致。
    """
    input_ids = torch.as_tensor(np.ascontiguousarray(arrays["input_ids"][b]),
                                dtype=torch.long, device=dev)
    attn = torch.as_tensor(np.ascontiguousarray(arrays["attn"][b]), dtype=torch.long, device=dev)
    feats = {m: torch.as_tensor(np.ascontiguousarray(arrays[m][b]), device=dev)
             for m in MM_MODALITIES}
    masks = {m: torch.as_tensor(np.ascontiguousarray(arrays["masks"][m][b]), device=dev)
             for m in C.MODALITIES}
    return input_ids, attn, feats, masks


def encode_text_hidden(model: MultiModalFT, input_ids: np.ndarray,
                       attn: np.ndarray,
                       batch_size: int = C.MM_FT_EVAL_BATCH) -> np.ndarray:
    """批量预计算文本塔表示 (N,MAX_POS,D_TEXT)，供评估期复用。

    消融/评估阶段的缺失注入只改 MAT 侧掩码与音频/视觉特征，**不动 BERT 输入**，
    因此同一份文本表示在 32 组条件下完全相同 —— 一次算好可省掉 32 次重复 BERT 前向。
    """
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


def predict_mm(model: MultiModalFT, arrays: Dict[str, Any],
               text: Optional[np.ndarray] = None,
               batch_size: int = C.MM_FT_EVAL_BATCH,
               device: Optional[str] = None) -> Dict[str, np.ndarray]:
    """批量推理；arrays 需含 input_ids/attn/audio/vision/masks。

    text 给定时直接用其作为文本特征（评估期用），否则现场跑文本塔。
    """
    dev = torch.device(device or C.DEVICE)
    model = model.to(dev)
    model.eval()
    regs: List[np.ndarray] = []
    clss: List[np.ndarray] = []
    gates: List[np.ndarray] = []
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
            clss.append(out["cls"].argmax(dim=-1).detach().to("cpu").numpy())
            gates.append(out["gate"].float().detach().to("cpu").numpy())
    return {"reg": np.concatenate(regs), "cls": np.concatenate(clss), "gate": np.concatenate(gates)}


# ---------------------------------------------------------------- 训练
def train_one_epoch_mm(model: MultiModalFT, opt: torch.optim.Optimizer,
                       sched: torch.optim.lr_scheduler.LambdaLR, arrays: Dict[str, Any],
                       idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                       dev: torch.device, batch_size: int,
                       miss_prob: float = C.MISS_AUG_PROB) -> float:
    """训练单轮：与主干一致 —— 每个 batch 按 miss_prob 对音频/视觉注入人工缺失。

    BERT 的 attention_mask 始终使用原始掩码，缺失只体现在 MAT 侧掩码与置零特征上。
    """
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
                    + C.LAMBDA_CLS * F.cross_entropy(out["cls"], cls_t))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), C.MM_FT_GRAD_CLIP)
        opt.step()
        sched.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def train_mm(model: MultiModalFT, arrays: Dict[str, Any], valid: Dict[str, Any],
             inj: Dict[str, float], epochs: int = C.MM_FT_EPOCHS) -> Dict[str, Any]:
    """多模态联合微调主循环：逐轮验证（完整输入）→ 按 Acc 早停 + 最优权重回滚。"""
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = make_optimizer(model)
    n = int(arrays["input_ids"].shape[0])
    idx = np.arange(n)
    rng = np.random.default_rng(C.SEED)
    steps_per_epoch = math.ceil(n / C.MM_FT_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: T7.lr_lambda(s, steps_per_epoch * epochs))

    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = _cpu_state(model)
    history: List[Dict[str, Any]] = []
    patience = C.MM_FT_PATIENCE
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch_mm(model, opt, sched, arrays, idx, inj, rng, dev, C.MM_FT_BATCH)
        # 文本塔每轮都在更新，故逐轮重算验证集文本表示（BERT 前向仅 1 遍）
        vtext = encode_text_hidden(model, valid["input_ids"], valid["attn"])
        met = eval_injected_mm(model, valid, vtext, 0.0, ())
        elapsed = round(time.time() - t0, 1)
        history.append({
            "epoch": ep, "train_loss": round(loss, 4), "lr_bert": round(opt.param_groups[0]["lr"], 8),
            "valid_acc": round(met["acc"], 4), "valid_f1_macro": round(met["f1_macro"], 4),
            "valid_f1_weighted": round(met["f1_weighted"], 4), "valid_mae": round(met["mae"], 4),
            "valid_pearson": round(met["pearson"], 4), "seconds": elapsed,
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
    """把当前权重拷到 CPU 保存，避免在显存里再留一份全量副本。"""
    return {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}


# ---------------------------------------------------------------- 评估
def eval_injected_mm(model: MultiModalFT, valid: Dict[str, Any], text: np.ndarray,
                     frac: float, mods: Tuple[int, ...], span: str = "random") -> Dict[str, float]:
    """验证集受控注入指定缺失后评估（同种子、同注入函数，与 `t5_full.eval_injected` 可比）。

    注：注入只改 MAT 侧掩码（并同步置零音频/视觉特征），BERT 的 attention_mask 保持原样，
    故 text 可沿用同一份预计算文本表示。
    """
    rng = np.random.default_rng(C.SEED + T5.EVAL_SEED_OFFSET)
    audio = valid["audio"].copy()
    vision = valid["vision"].copy()
    masks = {k: valid["masks"][k].copy() for k in C.MODALITIES}
    if frac > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j], {k: masks[k][j] for k in C.MODALITIES},
                              rng, frac, mods, span=span)
    view = {"input_ids": valid["input_ids"], "attn": valid["attn"],
            "audio": audio, "vision": vision, "masks": masks}
    pred = predict_mm(model, view, text=text, batch_size=C.MM_FT_EVAL_BATCH)
    return S.compute_metrics(pred["reg"], pred["cls"], valid["reg"], valid["cls"])


def run_ablation_mm(model: MultiModalFT, valid: Dict[str, Any]) -> List[Dict[str, Any]]:
    """§6.4 消融矩阵：矩阵定义直接复用 `t5_full` 常量，保证与主干逐条件可比。

    先一次性预计算文本表示，之后 32 组条件只重复前向 MAT 主干（BERT 不再参与）。
    """
    text = encode_text_hidden(model, valid["input_ids"], valid["attn"])
    rows: List[Dict[str, Any]] = []
    base = eval_injected_mm(model, valid, text, 0.0, ())
    rows.append({"dim": "baseline", "condition": "complete", "ratio": 0.0, "span": "-", **base})
    logger.info("[基线·完整输入] acc=%.4f f1=%.4f mae=%.4f pearson=%.4f",
                base["acc"], base["f1_macro"], base["mae"], base["pearson"])

    for name, mods in T5.ABLATION_TYPES:
        for frac in T5.ABLATION_RATIOS:
            met = eval_injected_mm(model, valid, text, frac, mods)
            rows.append({"dim": "type_x_ratio", "condition": name,
                         "ratio": frac, "span": "random", **met})
            logger.info("[类型×时长] %-3s %.0f%% | acc=%.4f f1=%.4f mae=%.4f pearson=%.4f",
                        name, frac * 100, met["acc"], met["f1_macro"], met["mae"], met["pearson"])

    for span in T5.ABLATION_SPANS:
        met = eval_injected_mm(model, valid, text, T5.SPAN_REF_RATIO, T5.SPAN_REF_TYPE, span=span)
        rows.append({"dim": "span", "condition": "T", "ratio": T5.SPAN_REF_RATIO,
                     "span": span, **met})
        logger.info("[缺失位置] %-4s (T %.0f%%) | acc=%.4f f1=%.4f mae=%.4f",
                    span, T5.SPAN_REF_RATIO * 100, met["acc"], met["f1_macro"], met["mae"])
    return rows


def predict_a3_mm(model: MultiModalFT, a3: List[Dict[str, Any]]) -> pd.DataFrame:
    """附件3 30 条推理（输出列与 `t5_full.predict_a3` 一致，便于两档对照）。"""
    tb = np.stack([it["text_bert"] for it in a3])
    audio = np.stack([it["audio"] for it in a3])
    vision = np.stack([it["vision"] for it in a3])
    view = {
        "input_ids": tb[:, 0, :], "attn": tb[:, 1, :], "audio": audio, "vision": vision,
        "masks": {"text": tb[:, 1, :].astype(bool),
                  "audio": M.signal_mask(audio), "vision": M.signal_mask(vision)},
    }
    pred = predict_mm(model, view)
    return pd.DataFrame({
        "id": [it["id"] for it in a3],
        "pred_polarity": [C.CLASS_NAMES[c] for c in pred["cls"]],
        "pred_score": np.round(pred["reg"], 4),
        "gate_text": np.round(pred["gate"][:, 0], 4),
        "gate_audio": np.round(pred["gate"][:, 1], 4),
        "gate_vision": np.round(pred["gate"][:, 2], 4),
    })


# ---------------------------------------------------------------- 主流程
def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("计算设备: %s", C.DEVICE)
    if C.DEVICE == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    metrics_out: Dict[str, Any] = {
        "budget": "mm_finetune", "seed": C.SEED, "device": C.DEVICE,
        "epochs_max": C.MM_FT_EPOCHS, "patience": C.MM_FT_PATIENCE, "batch": C.MM_FT_BATCH,
        "amp_bf16": bool(C.DEVICE == "cuda" and C.MM_FT_AMP),
        "lr_bert": C.FT_LR, "lr_head": C.MM_FT_LR_HEAD,
    }

    # ---------------- T0 数据 ----------------
    a2 = load_a2()
    tr = build_arrays(a2["train"], n=C.MM_FT_TRAIN_N)
    va = build_arrays(a2["valid"])
    metrics_out["data"] = {
        "train": int(tr["input_ids"].shape[0]), "valid": int(va["input_ids"].shape[0]),
        "valid_rate_text": float(va["masks"]["text"].mean()),
        "valid_rate_audio": float(va["masks"]["audio"].mean()),
        "valid_rate_vision": float(va["masks"]["vision"].mean()),
    }
    logger.info("数据加载: train=%d valid=%d（text 侧改由 BERT 现场编码）",
                tr["input_ids"].shape[0], va["input_ids"].shape[0])
    if C.MM_FT_TRAIN_N > 0:
        logger.warning("GMCM_MM_FT_TRAIN_N=%d 生效，本次仅用小规模子集（验证脚本用）",
                       C.MM_FT_TRAIN_N)

    # ---------------- T1 注入参数标定（用训练集全量统计，不受子集影响） ----------------
    full = a2_split_to_arrays(a2["train"])
    base = M.baseline_stats(full["audio"], full["vision"])
    a3 = load_a3_aligned()
    inj = M.calibrate_injection(base, M.summarize_a3(a3))
    metrics_out["injection_params"] = inj
    logger.info("注入标定: n_seg_mean=%.2f seg_len_mean=%.2f", inj["n_seg_mean"], inj["seg_len_mean"])

    # ---------------- T2 多模态联合微调 ----------------
    model = MultiModalFT(C.BERT_DIR)
    n_all = count_params(model)
    n_bert = count_params(model.bert)
    metrics_out["params_total"] = n_all
    metrics_out["params_bert"] = n_bert
    logger.info("参数量: 总 %.1fM（其中 BERT 文本塔 %.1fM，其余 MAT 主干 %.1fM）",
                n_all / 1e6, n_bert / 1e6, (n_all - n_bert) / 1e6)
    trained = train_mm(model, tr, va, inj)
    metrics_out["train"] = trained
    torch.save(model.state_dict(), C.MM_FT_CKPT)
    pd.DataFrame(trained["history"]).to_csv(C.MM_FT_TRAIN_CSV, index=False, encoding="utf-8-sig")
    logger.info("最优权重 → %s（第 %d 轮，acc=%.4f）",
                C.MM_FT_CKPT, trained["best"]["epoch"], trained["best"]["acc"])

    # ---------------- T3 消融矩阵（与主干同一 32 组） ----------------
    if C.MM_FT_ABLATION:
        rows = run_ablation_mm(model, va)
        pd.DataFrame(rows).to_csv(C.MM_FT_ABLATION_CSV, index=False, encoding="utf-8-sig")
        metrics_out["ablation_n"] = len(rows)
        logger.info("消融矩阵 %d 组 → %s", len(rows), C.MM_FT_ABLATION_CSV)
    else:
        metrics_out["ablation_n"] = 0
        logger.warning("GMCM_MM_FT_ABLATION=0，本次跳过消融矩阵")

    # 平凡基线（对照）
    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    metrics_out["trivial_baseline"] = {
        "majority_class": C.CLASS_NAMES[maj],
        "acc": float((va["cls"] == maj).mean()),
        "mae_mean_pred": float(np.abs(va["reg"] - tr["reg"].mean()).mean()),
    }
    logger.info("平凡基线: 多数类 Acc=%.4f, 均值回归 MAE=%.4f",
                metrics_out["trivial_baseline"]["acc"], metrics_out["trivial_baseline"]["mae_mean_pred"])

    # ---------------- T4 附件3 推理 ----------------
    pred_df = predict_a3_mm(model, a3)
    pred_df.to_csv(C.MM_FT_PRED_CSV, index=False, encoding="utf-8-sig")
    metrics_out["a3_pred_distribution"] = pred_df["pred_polarity"].value_counts().to_dict()
    logger.info("附件3 推理完成: %s", metrics_out["a3_pred_distribution"])

    metrics_out["total_seconds"] = round(time.time() - t_start, 1)
    C.MM_FT_METRICS.write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2, default=str),
                               encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；指标 → %s", metrics_out["total_seconds"], C.MM_FT_METRICS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
