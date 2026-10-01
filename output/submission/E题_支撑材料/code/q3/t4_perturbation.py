"""Q3-T4 解释质量验证：留一扰动一致性检验 + 情感词典重合率（建模报告 §7.3）。

**留一扰动**（防"自说自话"）：在附件2 验证集上抽样，对同一模态屏蔽同样数量 k 个位置，
比较三种取法的预测置信度下降：
  - evidence：归因重要度 top-k 位置（模型自己认定的关键证据）
  - random  ：随机 k 个有效位置（重复 Q3_RANDOM_REPEAT 次取均值）
  - lowest  ：重要度最低的 k 个位置（反证对照）
判据：Δconf(evidence) 应显著大于 Δconf(random) > Δconf(lowest)。
若证据遮蔽与随机遮蔽无差异，说明归因没有定位到真正有用的位置。

**情感词典重合率**：附件4 解释卡 top-5 文本证据词与内置英文情感词表的重合比例
（合理性抽样，检验"高权重词是否落在情感表达上"）。

产出：output/q3/q3_perturbation_summary.json、tables/t4_leave_one_out_perturbation.csv
运行：python code/q3/t4_perturbation.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_attribution import Attributor, load_trunk  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_perturbation")


# ---------------------------------------------------------------- 遮蔽评估
def forward_out(probe: Attributor, feats: Dict[str, np.ndarray],
                masks: Dict[str, np.ndarray]) -> Tuple[float, float, int]:
    """一次前向，返回 (回归输出, 预测类概率, 预测类索引)。"""
    model = probe.model
    t_feats = {m: torch.as_tensor(np.asarray(feats[m])[None], dtype=torch.float32)
               for m in C.MODALITIES}
    t_masks = {m: torch.as_tensor(np.asarray(masks[m])[None], dtype=torch.bool)
               for m in C.MODALITIES}
    with torch.no_grad():
        out = model(t_feats, t_masks)
    cls = int(out["cls"].argmax(dim=-1).item())
    return float(out["reg"].item()), float(torch.softmax(out["cls"], dim=-1)[0, cls].item()), cls


def mask_positions(masks: Dict[str, np.ndarray], modality: str,
                   positions: List[int]) -> Dict[str, np.ndarray]:
    """复制掩码并屏蔽指定模态的若干位置。"""
    out = {m: np.asarray(masks[m]).copy() for m in C.MODALITIES}
    for p in positions:
        out[modality][int(p)] = False
    return out


def perturb_row(probe: Attributor, feats: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
                rng: np.random.Generator) -> Dict[str, Any]:
    """单样本三种遮蔽协议的置信度下降。"""
    res = probe.explain(feats, masks)
    base_reg, base_conf, pred_cls = res["pred_score"], res["confidence"], res["pred_cls"]
    main = max(C.MODALITIES, key=lambda m: res["modality_mass"][m])
    valid = np.where(masks[main])[0]
    k = min(C.Q3_PERTURB_K, max(valid.size, 1))
    imp = res["importance"][main]
    top = list(valid[np.argsort(-imp[valid])][:k])
    low = list(valid[np.argsort(imp[valid])][:k])

    imp_grad = res["importance_grad"][main]
    top_grad = list(valid[np.argsort(-imp_grad[valid])][:k])
    low_grad = list(valid[np.argsort(imp_grad[valid])][:k])

    row: Dict[str, Any] = {"main_modality": main, "k": int(k), "n_valid_main": int(valid.size),
                           "confidence_base": round(base_conf, 4),
                           "contrib_text": round(res["contribution"][0], 4),
                           "contrib_audio": round(res["contribution"][1], 4),
                           "contrib_vision": round(res["contribution"][2], 4)}
    # evidence_grad：被检方法（rollout×梯度）给出的证据； occlusion 遮蔽是独立验证协议
    # evidence_occ：遮蔽法自身证据 —— 仅作自一致性核对，不作为独立证据
    protocols = (("evidence_grad", top_grad), ("lowest_grad", low_grad),
                 ("evidence_occ", top))
    for name, pos in protocols:
        reg, conf, _ = forward_out(probe, feats, mask_positions(masks, main, pos))
        row[f"dconf_{name}"] = round(base_conf - conf, 4)
        row[f"dreg_{name}"] = round(abs(base_reg - reg), 4)

    dconf_rand: List[float] = []
    dreg_rand: List[float] = []
    for _ in range(C.Q3_RANDOM_REPEAT):
        pos = list(rng.choice(valid, size=k, replace=False)) if valid.size >= k else list(valid)
        reg, conf, _ = forward_out(probe, feats, mask_positions(masks, main, pos))
        dconf_rand.append(base_conf - conf)
        dreg_rand.append(abs(base_reg - reg))
    row["dconf_random"] = round(float(np.mean(dconf_rand)), 4)
    row["dreg_random"] = round(float(np.mean(dreg_rand)), 4)

    # 整模态留一：整体屏蔽主导模态（与逐位置证据对照）
    reg, conf, _ = forward_out(probe, feats, mask_positions(masks, main, list(valid)))
    row["dconf_modality_drop"] = round(base_conf - conf, 4)
    row["dreg_modality_drop"] = round(abs(base_reg - reg), 4)
    row["pred_cls"] = pred_cls
    return row


# ---------------------------------------------------------------- 词典重合
def lexicon_overlap() -> Dict[str, Any]:
    """附件4 解释卡 top-5 文本证据词的合理性抽样。

    两个口径：
      - 全体词重合率：含功能词（"to"/"and" 等），会被功能词稀释，仅作下限参照
      - 内容词重合率：过滤 STOPWORDS 后，检验证据是否落在实义情感表达上
    """
    df = pd.read_csv(C.Q3_EXPLAIN_CSV, dtype={"id": str})
    vocab = set(C.SENTIMENT_WORDS)
    stops = set(C.STOPWORDS)
    hit_all = total_all = 0
    hit_cnt = total_cnt = 0
    per_sample: List[float] = []
    for text in df["evidence_text"].fillna(""):
        words = [w.split("#")[0].strip().lower() for w in str(text).split("|") if w.strip()]
        words = [w for w in words if w]
        if not words:
            continue
        hit_all += sum(1 for w in words if w in vocab)
        total_all += len(words)
        content = [w for w in words if w not in stops]
        if content:
            h = sum(1 for w in content if w in vocab)
            hit_cnt += h
            total_cnt += len(content)
            per_sample.append(h / len(content))
    return {
        "n_samples": int(len(per_sample)),
        "pooled_overlap_all": round(hit_all / total_all, 4) if total_all else 0.0,
        "content_word_overlap": round(hit_cnt / total_cnt, 4) if total_cnt else 0.0,
        "mean_content_overlap": round(float(np.mean(per_sample)), 4) if per_sample else 0.0,
        "n_words_all": int(total_all), "n_content_words": int(total_cnt),
    }


# ---------------------------------------------------------------- 主流程
def main() -> int:
    C.Q3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(va)

    rng = np.random.default_rng(C.SEED + C.Q3_PERTURB_SEED_OFFSET)
    idx = rng.choice(va["text"].shape[0], size=min(C.Q3_PERTURB_N, va["text"].shape[0]),
                     replace=False)
    idx = np.sort(idx)
    logger.info("验证集抽样 %d 条（全量 %d）", idx.size, va["text"].shape[0])

    probe = Attributor(load_trunk())
    rows: List[Dict[str, Any]] = []
    try:
        for n, i in enumerate(idx, start=1):
            feats = {m: va[m][i] for m in C.MODALITIES}
            masks = {m: va["masks"][m][i] for m in C.MODALITIES}
            r = perturb_row(probe, feats, masks, rng)
            r["valid_index"] = int(i)
            rows.append(r)
            if n % 25 == 0:
                logger.info("进度 %d/%d", n, idx.size)
    finally:
        probe.close()

    df = pd.DataFrame(rows)
    df.to_csv(C.Q3_PERTURB_CSV, index=False, encoding="utf-8-sig")

    keys = ("evidence_grad", "random", "lowest_grad", "evidence_occ", "modality_drop")
    summary: Dict[str, Any] = {
        "n": int(len(df)),
        "k": int(C.Q3_PERTURB_K),
        "mean_dconf": {c: round(float(df[f"dconf_{c}"].mean()), 4) for c in keys},
        "mean_dreg": {c: round(float(df[f"dreg_{c}"].mean()), 4) for c in keys},
        "win_rate_evidence_grad_vs_random": round(
            float((df["dconf_evidence_grad"] > df["dconf_random"]).mean()), 4),
        "win_rate_evidence_grad_vs_lowest": round(
            float((df["dconf_evidence_grad"] > df["dconf_lowest_grad"]).mean()), 4),
        "win_rate_evidence_occ_vs_random": round(
            float((df["dconf_evidence_occ"] > df["dconf_random"]).mean()), 4),
        "main_modality_distribution": df["main_modality"].value_counts().to_dict(),
        "mean_contribution": {m: round(float(df[f"contrib_{m}"].mean()), 4)
                              for m in C.MODALITIES},
        "lexicon": lexicon_overlap(),
    }
    C.Q3_PERTURB_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    logger.info("留一扰动 Δ|回归|：梯度证据=%.4f 随机=%.4f 最低=%.4f 遮蔽证据(自一致)=%.4f",
                summary["mean_dreg"]["evidence_grad"], summary["mean_dreg"]["random"],
                summary["mean_dreg"]["lowest_grad"], summary["mean_dreg"]["evidence_occ"])
    logger.info("梯度证据胜出率 vs 随机=%.1f%%；整模态屏蔽 Δ|回归|=%.4f",
                summary["win_rate_evidence_grad_vs_random"] * 100,
                summary["mean_dreg"]["modality_drop"])
    logger.info("内容词情感重合率=%.3f；汇总 → %s", summary["lexicon"]["content_word_overlap"],
                C.Q3_PERTURB_SUMMARY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
