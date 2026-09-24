"""Q2-T18 超级集成：跨**模型类型**与**种子**的双重多样性（本机 CPU 运行）。

**为什么这样做**（本项目已证实的规律）：
  - 同模型多种子的收益在 **6 种子附近饱和**（base 6→12 种子：Corr 0.6933→0.6921，无增益）；
  - 跨**模型类型**的多样性更值钱：t14 三档（冻特征 MAT + 仅文本微调 BERT + 多模态微调 BERT，
    均为单种子）已给出 Corr 0.6972 / MAE 0.5526，优于任何同模型多种子组合（0.693 量级）。
  因此把两类多样性合起来：t14 三档成员 + t17 各变体的 6/12 种子集成。

**成员**（t17 变体缺失仅告警跳过；但推荐配置的 4 个成员缺任何一个都**直接退出**，不静默降级）：
  main   冻特征 MAT（`mat_full.pt`，分类最强）
  t7     仅文本塔微调 BERT（`bert_text_ft.pt`，回归最强）
  t8     多模态联合微调（`mat_mm_ft.pt`；本机缺失时回落到云端回传位置 `MM_FT_CKPT_CLOUD`）
  t17_<v>  t17 变体 v ∈ {base, selfmm, dlfr, selfmm_dlfr} 的多**种子集成**：读
          `GMCM_T17_OUT`（默认 `output/q2/t17_results_12s`）下 `<v>_s<seed>/` 的
          valid_pred.npz / a3_pred.npz —— 由 `t17_variant_gpu.py` 逐 run 产出（需 GPU，
          生成命令见 `reports/CODE_OUTPUTS_MANIFEST.md` §6）

**集成方式与口径**：概率/回归**等权平均**为主结果；另给验证集网格搜索作上界参考（不作主结果）。
分类决策同时报告 **argmax** 与**训练集先验校正 τ=0.25**（后者只用训练集先验、不碰验证集，
t20 实测可在 Acc 几乎不变下把宏 F1 抬约 +1.0 pp）。

产出：
  output/q2/t18_super_ensemble_metrics.json、tables/t18_super_ensemble_metrics.csv
  output/q2/t18_final_a3_predictions.csv（**推荐配置的附件3 提交文件**）
  output/q2/t18_final_valid_pred.npz（推荐配置的验证集软概率，供后续阈值/集成分析）
运行：python code/q2/t18_super_ensemble.py
"""

from __future__ import annotations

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
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as T5  # noqa: E402
import t7_finetune_text as T7  # noqa: E402
import t8_finetune_mm as T8  # noqa: E402
from t0_data import a2_split_to_arrays, encode_text_bert, load_a2, load_a3_aligned  # noqa: E402
from t2_mat import MAT  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t18_super")

T17_ROOT = C.T17_OUT_DIR                          # t17 结果目录（base/selfmm 各 12 种子，dlfr/selfmm_dlfr 各 6 种子）
T17_VARIANTS: Tuple[str, ...] = C.T17_VARIANTS
PRIOR_TAU = 0.25
# 推荐配置：在 4 个**预先指定**的等权组合中选优（不是网格搜索，选择风险很低）。
# 依据：t14_plus_selfmm 在 Acc/宏F1/加权F1/MAE/Corr 上全面不劣于其余三个组合。
RECOMMENDED_COMBO = "t14_plus_selfmm"
# 推荐配置**必须**齐备的成员。缺任何一个都直接退出，**不允许静默降级**：
# 若 t17_selfmm 缺失，combos 会退化成 {main,t7,t8} = t14_three，Corr 由 0.6997 悄悄变成 0.6972，
# 论文引用的头条数字即失真。生成步骤见 reports/CODE_OUTPUTS_MANIFEST.md §6。
RECOMMENDED_REQUIRED: Tuple[str, ...] = ("main", "t7", "t8", "t17_selfmm")
WEIGHT_GRID: Tuple[float, ...] = (0.0, 0.5, 1.0)
T8_FALLBACK = C.MM_FT_CKPT_CLOUD
OUT_METRICS = C.T18_METRICS
OUT_CSV = C.T18_CSV
FINAL_A3_CSV = C.T18_FINAL_A3_CSV
FINAL_NPZ = C.T18_FINAL_NPZ


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- t17 变体种子集成（读回传产物）
def load_t17_member(variant: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """读取某变体全部种子的验证集/附件3 预测并做种子集成。"""
    val_runs = sorted(T17_ROOT.glob(f"{variant}_s*/valid_pred.npz"))
    a3_runs = sorted(T17_ROOT.glob(f"{variant}_s*/a3_pred.npz"))
    if not val_runs or not a3_runs:
        raise FileNotFoundError(f"{T17_ROOT} 缺 {variant} 的预测文件")
    vals = [dict(np.load(p)) for p in val_runs]
    a3s = [dict(np.load(p)) for p in a3_runs]
    val = {"reg": np.mean([v["reg"] for v in vals], axis=0),
           "prob": np.mean([v["cls_prob"] for v in vals], axis=0),
           "cls_true": vals[0]["cls_true"], "reg_true": vals[0]["reg_true"]}
    a3 = {"reg": np.mean([a["reg"] for a in a3s], axis=0),
          "prob": np.mean([a["cls_prob"] for a in a3s], axis=0),
          "ids": a3s[0]["ids"]}
    logger.info("[%s] 种子集成：%d 个种子（val %d 条 / a3 %d 条）",
                variant, len(val_runs), len(val["reg"]), len(a3["reg"]))
    return val, a3


# ---------------------------------------------------------------- 三档成员（即时推理）
def make_predictors(bert: Any, a3: List[Dict[str, Any]]
                    ) -> Dict[str, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]]:
    """对 main/t7/t8 三档分别推理验证集与附件3，返回 {名称: (val, a3)}。"""
    out: Dict[str, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = {}
    dev = torch.device(C.DEVICE)
    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    T5.build_masks(va)
    tb3 = np.stack([it["text_bert"] for it in a3])
    a3_audio = np.stack([it["audio"] for it in a3])
    a3_vision = np.stack([it["vision"] for it in a3])
    a3_masks = {"text": tb3[:, 1, :].astype(bool),
                "audio": M.signal_mask(a3_audio), "vision": M.signal_mask(a3_vision)}

    # --- main：冻特征 MAT（valid 用官方 text；a3 用 BERT 编码，二者实测 Pearson=1.0000 等价）
    model = MAT()
    model.load_state_dict(torch.load(C.FULL_CKPT, map_location="cpu"))
    model.to(dev).eval()
    val_feats = {"text": va["text"], "audio": va["audio"], "vision": va["vision"]}
    val_p = _infer_mat(model, val_feats, va["masks"], dev)
    a3_text = encode_text_bert(bert, tb3)
    a3_feats = {"text": a3_text, "audio": a3_audio, "vision": a3_vision}
    a3_p = _infer_mat(model, a3_feats, a3_masks, dev)
    out["main"] = (val_p, a3_p)

    # --- t7：仅文本塔微调
    m7 = T7.TextFT(C.BERT_DIR)
    m7.load_state_dict(torch.load(C.T7_FT_CKPT, map_location="cpu"))
    m7.to(dev).eval()
    out["t7"] = (_infer_text(m7, va["text_bert"], dev), _infer_text(m7, tb3, dev))

    # --- t8：多模态联合微调
    ckpt = C.MM_FT_CKPT if C.MM_FT_CKPT.exists() else T8_FALLBACK
    m8 = T8.MultiModalFT(C.BERT_DIR)
    m8.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m8.to(dev).eval()
    val_view = {"input_ids": va["text_bert"][:, 0, :], "attn": va["text_bert"][:, 1, :],
                "audio": va["audio"], "vision": va["vision"], "masks": va["masks"]}
    a3_view = {"input_ids": tb3[:, 0, :], "attn": tb3[:, 1, :],
               "audio": a3_audio, "vision": a3_vision, "masks": a3_masks}
    out["t8"] = (_infer_mm(m8, val_view, dev), _infer_mm(m8, a3_view, dev))
    return out


def _infer_mat(model: MAT, feats: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
               dev: torch.device) -> Dict[str, np.ndarray]:
    """MAT 推理：显式传入三模态特征与掩码（valid 与附件3 两条路径共用）。

    注意：**掩码必须单独传**。曾用 `masks | {"text": text_array}` 合并，会把 text 掩码覆盖成
    (N,50,768) 的特征矩阵，导致掩码语义被破坏（形状能过、结果是错的）。
    """
    regs, probs = [], []
    n = int(feats["audio"].shape[0])
    for i in range(0, n, C.EVAL_BATCH_SIZE):
        b = np.arange(i, min(i + C.EVAL_BATCH_SIZE, n))
        f, mk = S.batch_tensors({m: feats[m] for m in C.MODALITIES}, masks, b, str(dev))
        with torch.no_grad():
            out = model(f, mk)
        regs.append(out["reg"].float().cpu().numpy())
        probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


def _infer_text(model: T7.TextFT, text_bert: np.ndarray, dev: torch.device) -> Dict[str, np.ndarray]:
    ids = torch.as_tensor(text_bert[:, 0, :], dtype=torch.long, device=dev)
    attn = torch.as_tensor(text_bert[:, 1, :], dtype=torch.long, device=dev)
    regs, probs = [], []
    with torch.no_grad():
        for i in range(0, ids.shape[0], C.FT_BATCH):
            out = model(ids[i:i + C.FT_BATCH], attn[i:i + C.FT_BATCH])
            regs.append(out["reg"].float().cpu().numpy())
            probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


def _infer_mm(model: T8.MultiModalFT, view: Dict[str, Any], dev: torch.device) -> Dict[str, np.ndarray]:
    n = int(view["input_ids"].shape[0])
    regs, probs = [], []
    with torch.no_grad():
        for i in range(0, n, C.MM_FT_EVAL_BATCH):
            b = np.arange(i, min(i + C.MM_FT_EVAL_BATCH, n))
            ids, attn, feats, mk = T8.batch_mm(view, b, dev)
            out = model(ids, attn, feats, mk)
            regs.append(out["reg"].float().cpu().numpy())
            probs.append(_softmax(out["cls"].float().cpu().numpy()))
    return {"reg": np.concatenate(regs), "prob": np.concatenate(probs)}


# ---------------------------------------------------------------- 集成与评估
def blend(members: Dict[str, Dict[str, np.ndarray]],
          weights: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """按权重集成：成员字典直接含 prob/reg（valid 与 a3 两套成员同构，故无需区分 key）。"""
    total = sum(weights.get(n, 0.0) for n in members)
    if total <= 0:
        raise ValueError("权重全为 0")
    prob = sum(members[n]["prob"] * (weights.get(n, 0.0) / total) for n in members)
    reg = sum(members[n]["reg"] * (weights.get(n, 0.0) / total) for n in members)
    return reg, prob


def eval_decisions(reg: np.ndarray, prob: np.ndarray, cls_true: np.ndarray,
                   reg_true: np.ndarray, prior: np.ndarray) -> Dict[str, Dict[str, float]]:
    """同时给出 argmax 与训练集先验校正两种分类决策下的指标。"""
    arg = S.compute_metrics(reg, prob.argmax(1), reg_true, cls_true)
    adj = (prob / np.power(prior, PRIOR_TAU)[None, :]).argmax(1)
    return {"argmax": {k: round(v, 4) for k, v in arg.items()},
            "prior_adjusted": {k: round(v, 4) for k, v in
                               S.compute_metrics(reg, adj, reg_true, cls_true).items()}}


def main() -> int:
    t_start = time.time()
    S.set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("设备 %s；t17 结果目录 %s", C.DEVICE, T17_ROOT)
    if not T17_ROOT.is_dir():
        logger.error("缺少 t17 结果目录：%s", T17_ROOT)
        return 1

    val_members: Dict[str, Dict[str, np.ndarray]] = {}
    a3_members: Dict[str, Dict[str, np.ndarray]] = {}
    for v in T17_VARIANTS:
        try:
            val, a3 = load_t17_member(v)
        except FileNotFoundError as e:
            logger.warning("跳过 t17_%s（%s）", v, e)
            continue
        val_members[f"t17_{v}"] = val
        a3_members[f"t17_{v}"] = a3

    from transformers import AutoModel
    bert = AutoModel.from_pretrained(str(C.BERT_DIR))
    a3 = load_a3_aligned()
    for name, (val, a3p) in make_predictors(bert, a3).items():
        val_members[name] = val
        a3_members[name] = a3p

    # 推荐配置的成员必须齐备，否则**直接失败**（不产出任何文件），避免静默降级
    missing = [n for n in RECOMMENDED_REQUIRED if n not in val_members]
    if missing:
        logger.error("推荐配置 %s 缺成员 %s：本次不生成任何结果文件。\n"
                     "  请先按 reports/CODE_OUTPUTS_MANIFEST.md §6 生成 t17 产物：\n"
                     "    GMCM_VARIANT=<v> GMCM_SEED=<s> GMCM_T17_OUT=%s/<v>_s<s> \\\n"
                     "        python code/q2/t17_variant_gpu.py\n"
                     "  （base/selfmm 各 12 种子 42~53，dlfr/selfmm_dlfr 各 6 种子 42~47，需 GPU）",
                     RECOMMENDED_COMBO, missing, T17_ROOT)
        return 1

    # 验证集真值与训练集先验
    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    prior = np.bincount(tr["cls"], minlength=C.N_CLASSES).astype(np.float64)
    prior = prior / prior.sum()
    any_val = next(iter(val_members.values()))
    cls_true, reg_true = any_val["cls_true"], any_val["reg_true"]

    records: List[Dict[str, Any]] = []
    for n, p in val_members.items():
        met = eval_decisions(p["reg"], p["prob"], cls_true, reg_true, prior)
        records.append({"combo": n, "kind": "single", "weights": n,
                        **{f"argmax_{k}": v for k, v in met["argmax"].items()},
                        **{f"prior_{k}": v for k, v in met["prior_adjusted"].items()}})
        logger.info("[%s] acc=%.4f 宏F1=%.4f(先验 %.4f) mae=%.4f corr=%.4f", n,
                    met["argmax"]["acc"], met["argmax"]["f1_macro"],
                    met["prior_adjusted"]["f1_macro"], met["argmax"]["mae"], met["argmax"]["pearson"])

    # 组合：全等权 / t14 三档 / t14 三档 + t17 最佳变体
    combos = {
        "equal_all": {n: 1.0 for n in val_members},
        "t14_three": {n: 1.0 for n in ("main", "t7", "t8") if n in val_members},
        "t14_plus_selfmm": {n: 1.0 for n in ("main", "t7", "t8", "t17_selfmm") if n in val_members},
        "t14_plus_t17all": {n: (1.0 if not n.startswith("t17_") else 0.5) for n in val_members},
    }
    best_name, best_key, best_acc = "", "", -1.0
    for cname, w in combos.items():
        if sum(w.values()) <= 0:
            continue
        reg, prob = blend(val_members, w)
        met = eval_decisions(reg, prob, cls_true, reg_true, prior)
        records.append({"combo": cname, "kind": "ensemble",
                        "weights": "+".join(f"{k}:{v:g}" for k, v in w.items()),
                        **{f"argmax_{k}": v for k, v in met["argmax"].items()},
                        **{f"prior_{k}": v for k, v in met["prior_adjusted"].items()}})
        logger.info("[%s] acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f corr=%.4f",
                    cname, met["argmax"]["acc"], met["argmax"]["f1_macro"],
                    met["argmax"]["f1_weighted"], met["argmax"]["mae"], met["argmax"]["pearson"])
        if met["argmax"]["acc"] > best_acc:
            best_name, best_key, best_acc = cname, "argmax", met["argmax"]["acc"]

    # 上界参考：网格搜索（仅 3 个取值/维度，规模可控；**不作主结果**）
    names = list(val_members)
    grid_best = (-1.0, {})
    for w in itertools.product(WEIGHT_GRID, repeat=len(names)):
        if sum(w) <= 0:
            continue
        reg, prob = blend(val_members, dict(zip(names, w)))
        acc = float((prob.argmax(1) == cls_true).mean())
        if acc > grid_best[0]:
            grid_best = (acc, dict(zip(names, w)))
    reg, prob = blend(val_members, grid_best[1])
    met = eval_decisions(reg, prob, cls_true, reg_true, prior)
    records.append({"combo": "grid_ref_acc", "kind": "grid_ref",
                    "weights": "+".join(f"{k}:{v:g}" for k, v in grid_best[1].items()),
                    **{f"argmax_{k}": v for k, v in met["argmax"].items()},
                    **{f"prior_{k}": v for k, v in met["prior_adjusted"].items()}})
    logger.info("[网格参考·acc] acc=%.4f（仅上界参考，不作主结果）", met["argmax"]["acc"])

    # 推荐配置：预先指定的等权组合中的最优者（等权 = 无细粒度调参，过拟合风险低）
    rec_w = combos[RECOMMENDED_COMBO]
    v_reg, v_prob = blend(val_members, rec_w)
    a_reg, a_prob = blend(a3_members, rec_w)
    ids = a3_members[next(iter(a3_members))]["ids"]
    pos = (a_prob / np.power(prior, PRIOR_TAU)[None, :]).argmax(1)
    pd.DataFrame({"id": ids, "pred_polarity": [C.CLASS_NAMES[c] for c in pos],
                  "pred_score": np.round(a_reg, 4)}).to_csv(
        FINAL_A3_CSV, index=False, encoding="utf-8-sig")
    np.savez_compressed(FINAL_NPZ, reg=v_reg, cls_prob=v_prob,
                        cls_true=cls_true, reg_true=reg_true)
    final_met = eval_decisions(v_reg, v_prob, cls_true, reg_true, prior)
    logger.info("推荐配置=%s → 附件3 预测已写 %s；验证集 acc=%.4f 宏F1=%.4f(先验 %.4f) "
                "mae=%.4f corr=%.4f", RECOMMENDED_COMBO, FINAL_A3_CSV.name,
                final_met["argmax"]["acc"], final_met["argmax"]["f1_macro"],
                final_met["prior_adjusted"]["f1_macro"], final_met["argmax"]["mae"],
                final_met["argmax"]["pearson"])

    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    OUT_METRICS.write_text(json.dumps({
        "members": list(val_members), "n_valid": int(len(cls_true)),
        "prior_tau": PRIOR_TAU, "train_prior": [round(float(p), 4) for p in prior],
        "records": records,
        "recommended": {"combo": RECOMMENDED_COMBO, "weights": rec_w,
                        "metrics": final_met,
                        "selection_note": "在 4 个预先指定的等权组合中选优（非网格搜索）"},
        "note": f"推荐主结果 = {RECOMMENDED_COMBO}（等权，成员见 recommended.weights，"
                "不使用验证集调参）；equal_all / t14_three / t14_plus_t17all 为等权对照，"
                "grid_ref 仅作上界参考、不作主结果",
        "a3_pred_distribution": pd.Series(
            [C.CLASS_NAMES[c] for c in pos]).value_counts().to_dict(),
        "total_seconds": round(time.time() - t_start, 1),
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("完成 %.1fs → %s", time.time() - t_start, OUT_METRICS.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
