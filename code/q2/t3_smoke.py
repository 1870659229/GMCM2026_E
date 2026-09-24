"""Q2 smoke：端到端最小管线跑通（10 分钟预算）。

流程（对应建模报告 §9 的 Q2-T0~T4 最小闭环）：
  T0 数据接口 + BERT 口径校验 → T1 基线/检测/注入标定 → T2 MAT 训练（子集）
  → 验证评估（完整 + 缺失条件）→ T4 附件3 检测 + 推理
产出：output/q2/smoke_metrics.json、q2_smoke_predictions.csv、tables/*.csv
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
from t0_data import (a2_split_to_arrays, encode_text_bert, load_a2, load_a3_aligned,  # noqa: E402
                     load_bert, verify_text_encoding)
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t3_smoke")

# 消融预览条件：(名称, 缺失比例, 模态索引组)
CONDITIONS: List[Tuple[str, float, Tuple[int, ...]]] = [
    ("complete", 0.0, ()),
    ("text_missing_30", 0.3, (0,)),
    ("av_synced_missing_30", 0.3, (1, 2)),
    ("vision_missing_30", 0.3, (2,)),
]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = C.N_CLASSES) -> float:
    f1s: List[float] = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray,
                n_classes: int = C.N_CLASSES) -> float:
    """按真实类频加权的 F1（公开基准报的 F1-3 即此口径，便于横向对比）。"""
    counts = np.bincount(y_true, minlength=n_classes).astype(np.float64)
    per_class: List[float] = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    w = counts / max(counts.sum(), 1.0)
    return float(np.dot(w, np.asarray(per_class)))


def compute_metrics(reg_pred: np.ndarray, cls_pred: np.ndarray,
                    reg_true: np.ndarray, cls_true: np.ndarray) -> Dict[str, float]:
    """Acc / 宏 F1 / 加权 F1 / MAE / Pearson。"""
    pearson = float(np.corrcoef(reg_pred, reg_true)[0, 1]) if np.std(reg_pred) > 0 else 0.0
    return {
        "acc": float((cls_pred == cls_true).mean()),
        "f1_macro": macro_f1(cls_true, cls_pred),
        "f1_weighted": weighted_f1(cls_true, cls_pred),
        "mae": float(np.abs(reg_pred - reg_true).mean()),
        "pearson": pearson,
    }


def batch_tensors(feats: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
                  b: np.ndarray, device: Optional[str] = None) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    dev = torch.device(device or C.DEVICE)
    f = {m: torch.as_tensor(np.ascontiguousarray(feats[m][b]), device=dev) for m in C.MODALITIES}
    mk = {m: torch.as_tensor(np.ascontiguousarray(masks[m][b]), device=dev) for m in C.MODALITIES}
    return f, mk


def predict(model: MAT, feats: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
            batch_size: int = C.BATCH_SIZE, device: Optional[str] = None) -> Dict[str, np.ndarray]:
    dev = torch.device(device or C.DEVICE)
    model = model.to(dev)
    model.eval()
    regs: List[np.ndarray] = []
    clss: List[np.ndarray] = []
    gates: List[np.ndarray] = []
    n = int(feats["text"].shape[0])
    with torch.no_grad():
        for i in range(0, n, batch_size):
            b = np.arange(i, min(i + batch_size, n))
            f, mk = batch_tensors(feats, masks, b, dev)
            out = model(f, mk)
            regs.append(out["reg"].detach().to("cpu").numpy())
            clss.append(out["cls"].argmax(dim=-1).detach().to("cpu").numpy())
            gates.append(out["gate"].detach().to("cpu").numpy())
    return {"reg": np.concatenate(regs), "cls": np.concatenate(clss), "gate": np.concatenate(gates)}


def train_one_epoch(model: MAT, opt: torch.optim.Optimizer, arrays: Dict[str, Any],
                    idx: np.ndarray, inj: Dict[str, float], rng: np.random.Generator,
                    dev: torch.device, batch_size: int,
                    miss_prob: float = C.MISS_AUG_PROB) -> float:
    """训练单轮，返回平均损失；每个 batch 按 miss_prob 注入人工缺失（测试驱动增强）。

    miss_prob=0 表示不做缺失增强（Q3 对照主干训练用），其余口径完全一致。
    """
    model.train()
    perm = rng.permutation(idx)
    total, nb = 0.0, 0
    for i in range(0, len(perm), batch_size):
        b = perm[i:i + batch_size]
        audio = arrays["audio"][b].copy()
        vision = arrays["vision"][b].copy()
        amask = arrays["masks"]["audio"][b].copy()
        vmask = arrays["masks"]["vision"][b].copy()
        for j in range(len(b)):
            if rng.random() < miss_prob:
                M.inject_missing(audio[j], vision[j], amask[j], vmask[j], rng,
                                 inj["n_seg_mean"], inj["seg_len_mean"])
        feats = {"text": arrays["text"][b], "audio": audio, "vision": vision}
        masks = {"text": arrays["masks"]["text"][b], "audio": amask, "vision": vmask}
        f, mk = batch_tensors(feats, masks, np.arange(len(b)), dev)
        out = model(f, mk)
        reg_t = torch.as_tensor(arrays["reg"][b], device=dev)
        cls_t = torch.as_tensor(arrays["cls"][b], device=dev)
        loss = C.LAMBDA_REG * F.l1_loss(out["reg"].float(), reg_t) \
            + C.LAMBDA_CLS * F.cross_entropy(out["cls"], cls_t)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.detach())
        nb += 1
    return total / max(nb, 1)


def train_epochs(model: MAT, arrays: Dict[str, Any], idx: np.ndarray, inj: Dict[str, float],
                 epochs: int = C.SMOKE_EPOCHS, batch_size: int = C.BATCH_SIZE,
                 device: Optional[str] = None) -> List[float]:
    """连续训练若干轮（smoke 档用）；全量档的逐轮验证/早停见 t5_full。"""
    dev = torch.device(device or C.DEVICE)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(C.SEED)
    history: List[float] = []
    for ep in range(epochs):
        t0 = time.time()
        loss = train_one_epoch(model, opt, arrays, idx, inj, rng, dev, batch_size)
        history.append(loss)
        logger.info("epoch %d/%d loss=%.4f 用时 %.1fs", ep + 1, epochs, loss, time.time() - t0)
    return history


def eval_conditions(model: MAT, valid: Dict[str, np.ndarray],
                    device: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """验证集上逐缺失条件评估（同注入种子保证可比）。"""
    res: Dict[str, Dict[str, float]] = {}
    for name, frac, mods in CONDITIONS:
        rng = np.random.default_rng(C.SEED + 1)
        audio = valid["audio"].copy()
        vision = valid["vision"].copy()
        masks = {"text": valid["masks"]["text"].copy(),
                 "audio": valid["masks"]["audio"].copy(),
                 "vision": valid["masks"]["vision"].copy()}
        if frac > 0:
            for j in range(audio.shape[0]):
                M.inject_fraction(audio[j], vision[j], {k: masks[k][j] for k in C.MODALITIES},
                                  rng, frac, mods)
        feats = {"text": valid["text"], "audio": audio, "vision": vision}
        pred = predict(model, feats, masks, device=device)
        res[name] = compute_metrics(pred["reg"], pred["cls"], valid["reg"], valid["cls"])
        logger.info("[%s] acc=%.4f f1=%.4f mae=%.4f pearson=%.4f", name, res[name]["acc"],
                    res[name]["f1_macro"], res[name]["mae"], res[name]["pearson"])
    return res


def main() -> int:
    t_start = time.time()
    set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    metrics_out: Dict[str, Any] = {"budget": "smoke", "seed": C.SEED, "device": C.DEVICE}
    logger.info("计算设备: %s", C.DEVICE)

    # ---------------- T0 数据接口 ----------------
    t0 = time.time()
    a2 = load_a2()
    tr_raw = a2_split_to_arrays(a2["train"])
    va_raw = a2_split_to_arrays(a2["valid"])
    n_train = min(C.SMOKE_TRAIN_N, tr_raw["text"].shape[0])
    tr = {k: v[:n_train] for k, v in tr_raw.items() if isinstance(v, np.ndarray)}
    tr["ids"] = tr_raw["ids"][:n_train]
    logger.info("数据加载完成: train 子集=%d, valid=%d, 用时 %.1fs",
                n_train, va_raw["text"].shape[0], time.time() - t0)

    # 建模层掩码（信号存在性）
    for d in (tr, va_raw):
        d["masks"] = {
            "text": d["text_mask"],
            "audio": M.signal_mask(d["audio"]),
            "vision": M.signal_mask(d["vision"]),
        }
    metrics_out["data"] = {
        "train_subset": n_train, "valid": int(va_raw["text"].shape[0]),
        "valid_rate_audio": float(va_raw["masks"]["audio"].mean()),
        "valid_rate_vision": float(va_raw["masks"]["vision"].mean()),
        "valid_rate_text": float(va_raw["masks"]["text"].mean()),
    }

    # ---------------- T1 基线 / 检测 / 注入标定 ----------------
    t0 = time.time()
    base = M.baseline_stats(tr_raw["audio"], tr_raw["vision"])
    a3 = load_a3_aligned()
    a3_stats = M.summarize_a3(a3)
    inj = M.calibrate_injection(base, a3_stats)
    det = [M.detect_one(it["audio"], it["vision"], base) for it in a3]
    det_df = pd.DataFrame(det)
    metrics_out["baseline"] = base
    metrics_out["a3_stats"] = a3_stats
    metrics_out["injection_params"] = inj
    metrics_out["a3_detection"] = {
        "d1_precision_first_rate": float(det_df["anomaly"].mean()),
        "d1_n": int(det_df["anomaly"].sum()),
        "d2_high_recall_rate": float(det_df["anomaly_hr"].mean()),
        "d2_n": int(det_df["anomaly_hr"].sum()),
    }
    logger.info("基线/检测完成（%.1fs）：注入参数 n_seg=%.2f seg_len=%.2f；附件3 异常判定 D1 %d/30, D2 %d/30",
                time.time() - t0, inj["n_seg_mean"], inj["seg_len_mean"],
                metrics_out["a3_detection"]["d1_n"], metrics_out["a3_detection"]["d2_n"])

    # ---------------- T2 MAT 训练 ----------------
    model = MAT().to(C.DEVICE)
    metrics_out["model_params"] = count_params(model)
    logger.info("MAT 参数量: %.3fM", count_params(model) / 1e6)
    t0 = time.time()
    history = train_epochs(model, tr, np.arange(n_train), inj)
    metrics_out["train_history"] = history
    metrics_out["train_seconds"] = round(time.time() - t0, 1)

    # ---------------- 验证评估（含缺失条件预览） ----------------
    t0 = time.time()
    cond = eval_conditions(model, va_raw)
    metrics_out["valid_conditions"] = cond
    metrics_out["eval_seconds"] = round(time.time() - t0, 1)
    # 平凡基线（对照）
    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    metrics_out["trivial_baseline"] = {
        "majority_class": C.CLASS_NAMES[maj],
        "acc": float((va_raw["cls"] == maj).mean()),
        "mae_mean_pred": float(np.abs(va_raw["reg"] - tr["reg"].mean()).mean()),
    }
    logger.info("平凡基线: 多数类 Acc=%.4f, 均值回归 MAE=%.4f",
                metrics_out["trivial_baseline"]["acc"], metrics_out["trivial_baseline"]["mae_mean_pred"])

    # ---------------- T4 附件3 推理 ----------------
    t0 = time.time()
    _, bert = load_bert()
    tb = np.stack([it["text_bert"] for it in a3])
    a3_audio = np.stack([it["audio"] for it in a3])
    a3_vision = np.stack([it["vision"] for it in a3])
    a3_text = encode_text_bert(bert, tb)
    a3_masks = {"text": tb[:, 1, :].astype(bool),
                "audio": M.signal_mask(a3_audio), "vision": M.signal_mask(a3_vision)}
    a3_pred = predict(model, {"text": a3_text, "audio": a3_audio, "vision": a3_vision}, a3_masks)
    pred_df = pd.DataFrame({
        "id": [it["id"] for it in a3],
        "pred_polarity": [C.CLASS_NAMES[c] for c in a3_pred["cls"]],
        "pred_score": np.round(a3_pred["reg"], 4),
        "gate_text": np.round(a3_pred["gate"][:, 0], 4),
        "gate_audio": np.round(a3_pred["gate"][:, 1], 4),
        "gate_vision": np.round(a3_pred["gate"][:, 2], 4),
    })
    pred_df.to_csv(C.Q2_PRED_CSV, index=False, encoding="utf-8-sig")
    metrics_out["a3_predict_seconds"] = round(time.time() - t0, 1)
    metrics_out["a3_pred_distribution"] = pred_df["pred_polarity"].value_counts().to_dict()
    logger.info("附件3 推理完成: %s", metrics_out["a3_pred_distribution"])

    # ---------------- T0 口径校验（BERT(text_bert) vs 官方 text） ----------------
    ver = verify_text_encoding(tr_raw, bert, n=32)
    metrics_out["text_encoding_verify"] = ver
    logger.info("口径校验: Pearson mean=%.6f min=%.6f (n=%d)",
                ver["pearson_mean"], ver["pearson_min"], ver["n_checked"])

    metrics_out["total_seconds"] = round(time.time() - t_start, 1)
    C.SMOKE_METRICS.write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；指标 → %s", metrics_out["total_seconds"], C.SMOKE_METRICS)
    logger.info("附件3 预测 → %s", C.Q2_PRED_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())