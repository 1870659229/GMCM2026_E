"""Q2-T14 三档集成：冻特征主干 + 文本微调 + 多模态联合微调（概率/回归平均）。

**动机**：三档模型的强项是**互补**的，而不是单调递增的：
  - 冻特征主干 MAT：分类最强（Acc 0.6484 / 宏F1 0.6254），长于分类边界
  - t7 仅文本微调 BERT：**回归最强**（MAE 0.5628 / Corr 0.6899，单种子）
  - t8 多模态联合微调：回归强（Corr 0.6753±0.0085，3 种子）、分类偏弱

  集成把"分类强的"与"回归强的"合起来，且**不引入新数据、不越赛题"唯一数据源"红线**，
  是本项目性价比最高的提点手段。

**集成方式**：
  - 分类：各档 softmax 概率**加权平均**后取 argmax（概率平均优于多数投票，保留了置信度）
  - 回归：各档预测**加权平均**
  - 主结果用**等权**；另给"验证集网格搜索最优权重"仅作上界参考（在验证集上搜权重有过拟合风险，
    不作为主结果，论文中须注明）

产出：output/q2/t14_ensemble_metrics.json、tables/t14_ensemble_metrics.csv
运行：python code/q2/t14_ensemble.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as T5  # noqa: E402
import t7_finetune_text as T7  # noqa: E402
import t8_finetune_mm as T8  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_mat import MAT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t14_ensemble")

WEIGHT_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)   # 网格搜索取值（归一化后使用）
T8_FALLBACK = C.MM_FT_CKPT_CLOUD        # 云端回传权重的位置（见 config.py）


def _softmax(z: np.ndarray) -> np.ndarray:
    """数值稳定的行 softmax。"""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- 逐档推理
def _predict_mat(ckpt: Path, va: Dict[str, Any], device: str) -> Dict[str, np.ndarray]:
    """MAT 结构通用推理（冻特征主干与 M3S 元采样权重共用同一接口）。"""
    if not ckpt.exists():
        raise FileNotFoundError(f"未找到 MAT 权重：{ckpt}")
    model = MAT()
    model.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
    model.to(device).eval()
    regs: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    n = va["text"].shape[0]
    with torch.no_grad():
        for i in range(0, n, C.EVAL_BATCH_SIZE):
            b = np.arange(i, min(i + C.EVAL_BATCH_SIZE, n))
            f, mk = S.batch_tensors(
                {"text": va["text"], "audio": va["audio"], "vision": va["vision"]},
                va["masks"], b, device)
            out = model(f, mk)
            regs.append(out["reg"].float().cpu().numpy())
            probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


def predict_main(va: Dict[str, Any], device: str) -> Dict[str, np.ndarray]:
    """冻特征主干 MAT（mat_full.pt）。"""
    return _predict_mat(C.FULL_CKPT, va, device)


def predict_m3s(va: Dict[str, Any], device: str) -> Dict[str, np.ndarray]:
    """M3S 元采样训练的主干（mat_m3s.pt，缺失鲁棒性更强）。"""
    return _predict_mat(C.M3S_CKPT, va, device)


def predict_t7(va: Dict[str, Any], device: str) -> Dict[str, np.ndarray]:
    """t7 仅文本塔微调 BERT（bert_text_ft.pt）。"""
    model = T7.TextFT(C.BERT_DIR)
    model.load_state_dict(torch.load(C.T7_FT_CKPT, map_location=torch.device("cpu")))
    model.to(device).eval()
    tb = va["text_bert"]
    ids = torch.as_tensor(tb[:, 0, :], dtype=torch.long, device=device)
    attn = torch.as_tensor(tb[:, 1, :], dtype=torch.long, device=device)
    regs: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, ids.shape[0], C.FT_BATCH):
            out = model(ids[i:i + C.FT_BATCH], attn[i:i + C.FT_BATCH])
            regs.append(out["reg"].float().cpu().numpy())
            probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


def predict_t8(va: Dict[str, Any], device: str) -> Dict[str, np.ndarray]:
    """t8 多模态联合微调（云端训好的 mat_mm_ft.pt）。"""
    ckpt = C.MM_FT_CKPT if C.MM_FT_CKPT.exists() else T8_FALLBACK
    if not ckpt.exists():
        raise FileNotFoundError(f"未找到 t8 权重：{ckpt}")
    model = T8.MultiModalFT(C.BERT_DIR)
    model.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
    model.to(device).eval()
    view = {"input_ids": va["text_bert"][:, 0, :], "attn": va["text_bert"][:, 1, :],
            "audio": va["audio"], "vision": va["vision"], "masks": va["masks"]}
    n = view["input_ids"].shape[0]
    regs: List[np.ndarray] = []
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, n, C.MM_FT_EVAL_BATCH):
            b = np.arange(i, min(i + C.MM_FT_EVAL_BATCH, n))
            ids, attn, feats, mk = T8.batch_mm(view, b, torch.device(device))
            out = model(ids, attn, feats, mk)
            regs.append(out["reg"].float().cpu().numpy())
            probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


MODEL_PREDICTORS: Tuple[Tuple[str, Callable[[Dict[str, Any], str], Dict[str, np.ndarray]]], ...] = (
    ("main", predict_main), ("m3s", predict_m3s), ("t7", predict_t7), ("t8", predict_t8),
)


def collect_predictions(va: Dict[str, Any], device: str,
                        wanted: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """逐档推理并打印各自单独指标（按 wanted 过滤，缺权重则跳过）。"""
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, fn in MODEL_PREDICTORS:
        if name not in wanted:
            continue
        try:
            out[name] = fn(va, device)
        except (FileNotFoundError, KeyError, RuntimeError) as e:
            logger.warning("[%s] 跳过（%s: %s）", name, type(e).__name__, e)
            continue
        met = S.compute_metrics(out[name]["reg"], out[name]["prob"].argmax(1),
                                va["reg"], va["cls"])
        logger.info("[%s] 单独 acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f",
                    name, met["acc"], met["f1_macro"], met["f1_weighted"],
                    met["mae"], met["pearson"])
    return out


def ensemble(preds: Dict[str, Dict[str, np.ndarray]],
             weights: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """按权重集成：概率加权平均、回归加权平均（权重自动归一化）。"""
    total = sum(weights.get(n, 0.0) for n in preds)
    if total <= 0:
        raise ValueError("权重全为 0，无法集成")
    prob = sum(preds[n]["prob"] * (weights.get(n, 0.0) / total) for n in preds)
    reg = sum(preds[n]["reg"] * (weights.get(n, 0.0) / total) for n in preds)
    return reg, prob.argmax(axis=1)


def grid_search(preds: Dict[str, Dict[str, np.ndarray]], va: Dict[str, Any]
                ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """验证集网格搜索最优权重与最优综合解（**仅作上界参考，不是主结果**）。"""
    names = list(preds)
    best_acc: Tuple[float, Dict[str, float]] = (-1.0, {})
    best_sum: Tuple[float, Dict[str, float]] = (-1e9, {})
    for w in itertools.product(WEIGHT_GRID, repeat=len(names)):
        if sum(w) <= 0:
            continue
        rec = dict(zip(names, w))
        reg, cls = ensemble(preds, rec)
        met = S.compute_metrics(reg, cls, va["reg"], va["cls"])
        if met["acc"] > best_acc[0]:
            best_acc = (met["acc"], rec)
        score = met["acc"] + met["pearson"]      # 分类与回归的等权综合
        if score > best_sum[0]:
            best_sum = (score, rec)
    return best_acc[1], best_sum[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Q2 多档集成")
    ap.add_argument("--members", default="main,t7,t8",
                    help="参与集成的档位，逗号分隔（可选 main/m3s/t7/t8；默认 main,t7,t8）")
    ap.add_argument("--tag", default="", help="结果文件名后缀，便于多组合并存")
    args = ap.parse_args()
    wanted = [m.strip() for m in args.members.split(",") if m.strip()]

    t_start = time.time()
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    S.set_seed(C.SEED)
    logger.info("计算设备: %s；集成成员：%s", C.DEVICE, "+".join(wanted))

    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    T5.build_masks(va)

    preds = collect_predictions(va, C.DEVICE, wanted)
    if len(preds) < 2:
        logger.error("可用档位不足 2 个，无法集成")
        return 1

    records: List[Dict[str, Any]] = []
    for name, p in preds.items():
        met = S.compute_metrics(p["reg"], p["prob"].argmax(1), va["reg"], va["cls"])
        records.append({"combo": name, "kind": "single", "weights": name, **met})

    names = list(preds)
    equal = {n: 1.0 for n in names}
    reg, cls = ensemble(preds, equal)
    met = S.compute_metrics(reg, cls, va["reg"], va["cls"])
    records.append({"combo": "equal", "kind": "ensemble",
                    "weights": "+".join(names), **met})
    logger.info("[等权集成] acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f",
                met["acc"], met["f1_macro"], met["f1_weighted"], met["mae"], met["pearson"])

    # 上界参考：验证集网格搜索（有过拟合验证集的风险，仅作分析）
    w_acc, w_sum = grid_search(preds, va)
    refs: Dict[str, Any] = {}
    for tag, w in (("grid_acc", w_acc), ("grid_acc_corr", w_sum)):
        r, c = ensemble(preds, w)
        m = S.compute_metrics(r, c, va["reg"], va["cls"])
        records.append({"combo": f"{tag}", "kind": "grid_ref",
                        "weights": "+".join(f"{k}:{v:g}" for k, v in w.items()), **m})
        refs[tag] = {"weights": w, "metrics": m}
        logger.info("[网格参考·%s] acc=%.4f 宏F1=%.4f mae=%.4f corr=%.4f",
                    tag, m["acc"], m["f1_macro"], m["mae"], m["pearson"])

    tag = f"_{args.tag}" if args.tag else ""
    csv_path = C.T14_CSV.with_name(f"{C.T14_CSV.stem}{tag}{C.T14_CSV.suffix}")
    metrics_path = C.T14_METRICS.with_name(f"{C.T14_METRICS.stem}{tag}{C.T14_METRICS.suffix}")
    pd.DataFrame(records).to_csv(csv_path, index=False, encoding="utf-8-sig")
    out: Dict[str, Any] = {
        "budget": "ensemble", "device": C.DEVICE, "seed": C.SEED,
        "members": names, "n_valid": int(va["cls"].shape[0]),
        "records": records, "grid_refs": refs,
        "note": "grid_ref 系列在验证集上搜权重，仅作上界参考，不作为主结果",
        "total_seconds": round(time.time() - t_start, 1),
    }
    metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                            encoding="utf-8")
    logger.info("全部完成，总耗时 %.1fs；产出 → %s / %s",
                out["total_seconds"], metrics_path.name, csv_path.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
