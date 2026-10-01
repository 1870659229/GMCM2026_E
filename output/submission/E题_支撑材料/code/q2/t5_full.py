"""Q2-T5 全量训练 + 完整消融矩阵（对应建模报告 §6.4），CPU/GPU 通用。

流程：
  T0 附件2 全量 train/valid 加载 + 掩码 → T1 注入参数标定（复用 t1_missing）
  → T2 全量训练：FULL_EPOCHS 轮，逐轮在验证集（完整输入）上评估，
       按 Acc 早停（FULL_PATIENCE）并保留最优权重
  → T3 消融矩阵：缺失类型 7 组 × 缺失时长 4 组（28 组）+ 缺失位置 3 组，共 31 组
  → T4 附件3 推理（用最优权重）

产物：output/q2/full_metrics.json、q2_predictions.csv、mat_full.pt、
      output/q2/tables/t5_train_history.csv、t5_ablation_matrix.csv

复用 t3_smoke 的批组装/推理/指标/单轮训练工具，保证 smoke 档与全量档口径一致。
运行：python t5_full.py        （设备由 config.DEVICE 自动决定）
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402  （复用批组装/推理/指标/单轮训练）
from t0_data import (a2_split_to_arrays, encode_text_bert, load_a2,  # noqa: E402
                     load_a3_aligned, load_bert)
from t2_mat import MAT, count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t5_full")

# ---------------------------------------------------------------- 消融矩阵定义（§6.4）
# 缺失类型：单缺 T/A/V + 双缺 TA/TV/AV + 三模态段级 TAV
ABLATION_TYPES: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("T", (0,)), ("A", (1,)), ("V", (2,)),
    ("TA", (0, 1)), ("TV", (0, 2)), ("AV", (1, 2)), ("TAV", (0, 1, 2)),
)
ABLATION_RATIOS: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)   # 缺失时长（占有效位置比例）
ABLATION_SPANS: Tuple[str, ...] = ("head", "mid", "tail")     # 缺失位置窗口
SPAN_REF_TYPE: Tuple[int, ...] = (0,)                         # 位置维度参照：文本单缺
SPAN_REF_RATIO: float = 0.3                                   # 位置维度参照比例
EVAL_SEED_OFFSET = 1                                          # 评估注入种子偏移（与训练分离）


def build_masks(d: Dict[str, Any]) -> None:
    """原地补建模层掩码（信号存在性）：text=attention_mask，audio/vision=非全零行。"""
    d["masks"] = {
        "text": d["text_mask"],
        "audio": M.signal_mask(d["audio"]),
        "vision": M.signal_mask(d["vision"]),
    }


def eval_injected(model: MAT, valid: Dict[str, np.ndarray], frac: float,
                  mods: Tuple[int, ...], span: str = "random") -> Dict[str, float]:
    """验证集受控注入指定缺失后评估（固定种子，各条件间可比）。"""
    rng = np.random.default_rng(C.SEED + EVAL_SEED_OFFSET)
    audio = valid["audio"].copy()
    vision = valid["vision"].copy()
    masks = {k: valid["masks"][k].copy() for k in C.MODALITIES}
    if frac > 0:
        for j in range(audio.shape[0]):
            M.inject_fraction(audio[j], vision[j],
                              {k: masks[k][j] for k in C.MODALITIES},
                              rng, frac, mods, span=span)
    pred = S.predict(model, {"text": valid["text"], "audio": audio, "vision": vision},
                     masks, batch_size=C.EVAL_BATCH_SIZE)
    return S.compute_metrics(pred["reg"], pred["cls"], valid["reg"], valid["cls"])


def train_full(model: MAT, arrays: Dict[str, Any], valid: Dict[str, np.ndarray],
               inj: Dict[str, float], miss_prob: float = C.MISS_AUG_PROB,
               epochs: int = C.FULL_EPOCHS) -> Dict[str, Any]:
    """全量训练：逐轮验证（完整输入 Acc），早停并保留最优权重。

    miss_prob=0 时即为"无缺失增强"对照主干（Q3 方案 B 复用本函数）。
    """
    dev = torch.device(C.DEVICE)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(C.SEED)
    idx = np.arange(arrays["text"].shape[0])
    best: Dict[str, Any] = {"acc": -1.0, "epoch": 0}
    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict[str, Any]] = []
    patience = C.FULL_PATIENCE
    for ep in range(1, epochs + 1):
        t0 = time.time()
        loss = S.train_one_epoch(model, opt, arrays, idx, inj, rng, dev, C.BATCH_SIZE,
                                 miss_prob=miss_prob)
        met = eval_injected(model, valid, 0.0, ())
        elapsed = round(time.time() - t0, 1)
        history.append({
            "epoch": ep, "train_loss": round(loss, 4),
            "valid_acc": round(met["acc"], 4), "valid_f1": round(met["f1_macro"], 4),
            "valid_mae": round(met["mae"], 4), "valid_pearson": round(met["pearson"], 4),
            "seconds": elapsed,
        })
        logger.info("epoch %d/%d loss=%.4f | valid acc=%.4f f1=%.4f mae=%.4f pearson=%.4f | %.1fs",
                    ep, epochs, loss, met["acc"], met["f1_macro"], met["mae"],
                    met["pearson"], elapsed)
        if met["acc"] > best["acc"]:
            best = {"acc": met["acc"], "f1_macro": met["f1_macro"], "mae": met["mae"],
                    "pearson": met["pearson"], "epoch": ep}
            best_state = copy.deepcopy(model.state_dict())
            patience = C.FULL_PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                logger.info("早停：第 %d 轮起连续 %d 轮无提升（最优在第 %d 轮）",
                            ep, C.FULL_PATIENCE, best["epoch"])
                break
    model.load_state_dict(best_state)
    return {"history": history, "best": best}


def run_ablation(model: MAT, valid: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """§6.4 消融矩阵：基线 + 类型×时长 28 组 + 位置 3 组。"""
    rows: List[Dict[str, Any]] = []
    base = eval_injected(model, valid, 0.0, ())
    rows.append({"dim": "baseline", "condition": "complete", "ratio": 0.0,
                 "span": "-", **base})
    logger.info("[基线·完整输入] acc=%.4f f1=%.4f mae=%.4f pearson=%.4f",
                base["acc"], base["f1_macro"], base["mae"], base["pearson"])

    for name, mods in ABLATION_TYPES:
        for frac in ABLATION_RATIOS:
            met = eval_injected(model, valid, frac, mods)
            rows.append({"dim": "type_x_ratio", "condition": name,
                         "ratio": frac, "span": "random", **met})
            logger.info("[类型×时长] %-3s %.0f%% | acc=%.4f f1=%.4f mae=%.4f pearson=%.4f",
                        name, frac * 100, met["acc"], met["f1_macro"], met["mae"], met["pearson"])

    for span in ABLATION_SPANS:
        met = eval_injected(model, valid, SPAN_REF_RATIO, SPAN_REF_TYPE, span=span)
        rows.append({"dim": "span", "condition": "T", "ratio": SPAN_REF_RATIO,
                     "span": span, **met})
        logger.info("[缺失位置] %-4s (T %.0f%%) | acc=%.4f f1=%.4f mae=%.4f",
                    span, SPAN_REF_RATIO * 100, met["acc"], met["f1_macro"], met["mae"])
    return rows


def predict_a3(model: MAT, a3: List[Dict[str, Any]], bert: Any) -> pd.DataFrame:
    """附件3 30 条推理，返回预测表。"""
    tb = np.stack([it["text_bert"] for it in a3])
    a3_audio = np.stack([it["audio"] for it in a3])
    a3_vision = np.stack([it["vision"] for it in a3])
    a3_text = encode_text_bert(bert, tb)
    a3_masks = {"text": tb[:, 1, :].astype(bool),
                "audio": M.signal_mask(a3_audio), "vision": M.signal_mask(a3_vision)}
    pred = S.predict(model, {"text": a3_text, "audio": a3_audio, "vision": a3_vision},
                     a3_masks, batch_size=C.EVAL_BATCH_SIZE)
    return pd.DataFrame({
        "id": [it["id"] for it in a3],
        "pred_polarity": [C.CLASS_NAMES[c] for c in pred["cls"]],
        "pred_score": np.round(pred["reg"], 4),
        "gate_text": np.round(pred["gate"][:, 0], 4),
        "gate_audio": np.round(pred["gate"][:, 1], 4),
        "gate_vision": np.round(pred["gate"][:, 2], 4),
    })


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)  # 固定 torch/numpy 种子，保证权重初始化与训练可复现
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("计算设备: %s", C.DEVICE)
    if C.DEVICE == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    metrics_out: Dict[str, Any] = {"budget": "full", "seed": C.SEED, "device": C.DEVICE,
                                   "epochs_max": C.FULL_EPOCHS}

    # ---------------- T0 数据接口（全量） ----------------
    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    for d in (tr, va):
        build_masks(d)
    metrics_out["data"] = {
        "train": int(tr["text"].shape[0]), "valid": int(va["text"].shape[0]),
        "valid_rate_text": float(va["masks"]["text"].mean()),
        "valid_rate_audio": float(va["masks"]["audio"].mean()),
        "valid_rate_vision": float(va["masks"]["vision"].mean()),
    }
    logger.info("数据加载: train=%d valid=%d", tr["text"].shape[0], va["text"].shape[0])

    # ---------------- T1 注入参数标定 ----------------
    base = M.baseline_stats(tr["audio"], tr["vision"])
    a3 = load_a3_aligned()
    inj = M.calibrate_injection(base, M.summarize_a3(a3))
    metrics_out["injection_params"] = inj
    logger.info("注入标定: n_seg_mean=%.2f seg_len_mean=%.2f", inj["n_seg_mean"], inj["seg_len_mean"])

    # ---------------- T2 全量训练 ----------------
    model = MAT()
    metrics_out["model_params"] = count_params(model)
    logger.info("MAT 参数量: %.3fM", count_params(model) / 1e6)
    trained = train_full(model, tr, va, inj)
    metrics_out["train"] = trained
    torch.save(model.state_dict(), C.FULL_CKPT)
    logger.info("最优权重 → %s（第 %d 轮，acc=%.4f）",
                C.FULL_CKPT, trained["best"]["epoch"], trained["best"]["acc"])

    # ---------------- T3 消融矩阵 ----------------
    rows = run_ablation(model, va)
    pd.DataFrame(rows).to_csv(C.ABLATION_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(trained["history"]).to_csv(C.TRAIN_LOG_CSV, index=False, encoding="utf-8-sig")
    metrics_out["ablation_n"] = len(rows)
    logger.info("消融矩阵 %d 组 → %s", len(rows), C.ABLATION_CSV)

    # 平凡基线（对照）
    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    metrics_out["trivial_baseline"] = {
        "majority_class": C.CLASS_NAMES[maj],
        "acc": float((va["cls"] == maj).mean()),
        "mae_mean_pred": float(np.abs(va["reg"] - tr["reg"].mean()).mean()),
    }

    # ---------------- T4 附件3 推理 ----------------
    _, bert = load_bert()
    pred_df = predict_a3(model, a3, bert)
    pred_df.to_csv(C.Q2_FULL_PRED_CSV, index=False, encoding="utf-8-sig")
    metrics_out["a3_pred_distribution"] = pred_df["pred_polarity"].value_counts().to_dict()
    logger.info("附件3 推理完成: %s", metrics_out["a3_pred_distribution"])

    metrics_out["total_seconds"] = round(time.time() - t_start, 1)
    C.FULL_METRICS.write_text(
        json.dumps(metrics_out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；指标 → %s", metrics_out["total_seconds"], C.FULL_METRICS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
