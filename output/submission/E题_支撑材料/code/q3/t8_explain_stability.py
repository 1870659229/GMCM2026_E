"""Q3-T8 解释稳定性分析：跨种子的解释一致性（赛题"可量化、**可复核**"要求的补强）。

**动机**：解释方法的可信度有两层——①方法内部（遮蔽 vs 梯度一致性，t3 已测 Spearman
0.22~0.83）；②**跨模型重训的一致性**：换一个随机种子重训同结构模型，解释是否还指向
同样的证据？若解释只在特定种子下成立，则"可复核"不成立。本脚本回答 ②。

**设计**：3 个独立种子（42/43/44）的 Q3 对照主干（结构相同、仅随机性不同），对附件4 的
20 条样本分别做归因，按模型两两配对（42-43 / 42-44 / 43-44）计算：

  - 时间级一致性：各模态重要度向量的 **Kendall τ**（秩一致，对幅度不敏感）与
    **top-k 重合率**（|top5 ∩ top5| / 5，解释卡实际展示的就是 top-k）
  - 模态级一致性：作用程度 **argmax 主导模态的一致率**（3 选 1 的随机基线 = 1/3）

**判读基准**：τ 与重合率显著高于"独立随机排列"的期望水平即认为解释稳定。
作为参照，n=50 的两个独立随机排列的 Kendall τ 期望为 0（±1.96σ ≈ ±0.24），
top-5 重合的随机期望 = k²/n = 25/50 = 0.5 个重合（重合率 0.1）。

产出：output/q3/q3_explain_stability.json、tables/q3_explain_stability.csv
运行：python code/q3/t8_explain_stability.py
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
from t0_data import load_a4_aligned  # noqa: E402
from t2_attribution import Attributor, load_trunk  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_stability")

CKPTS: Dict[str, Path] = {
    "seed42": C.Q3_NOAUG_CKPT,
    "seed43": C.Q3_NOAUG_CKPT.with_name("mat_q3_noaug_s43.pt"),
    "seed44": C.Q3_NOAUG_CKPT.with_name("mat_q3_noaug_s44.pt"),
}
TOPK = C.Q3_TOPK_TEXT
OUT_JSON = C.Q3_OUT_DIR / "q3_explain_stability.json"
OUT_CSV = C.Q3_TABLE_DIR / "q3_explain_stability.csv"


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall τ-a（一致对 − 不一致对）/ 总对数；对幅度不敏感，只看排序。"""
    n = len(a)
    if n < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    conc = disc = 0
    for i, j in itertools.combinations(range(n), 2):
        da = a[i] - a[j]
        db = b[i] - b[j]
        s = da * db
        conc += s > 0
        disc += s < 0
    return (conc - disc) / (n * (n - 1) / 2)


def topk_overlap(a: np.ndarray, b: np.ndarray, valid: np.ndarray, k: int) -> float:
    """top-k 位置重合率：|A∩B| / k（各自只在有效位置内取 top-k）。"""
    va = np.where(valid)[0]
    top_a = set(va[np.argsort(-a[va])[:k]].tolist())
    top_b = set(va[np.argsort(-b[va])[:k]].tolist())
    return len(top_a & top_b) / k if k else float("nan")


def importance_for(model_ckpt: Path, items: List[Dict[str, Any]]
                   ) -> List[Dict[str, Any]]:
    """对 20 条样本逐条归因，返回重要度向量与模态权重。"""
    model = load_trunk(model_ckpt)
    probe = Attributor(model)
    out: List[Dict[str, Any]] = []
    try:
        for it in items:
            audio = np.asarray(it["audio"], dtype=np.float32)
            vision = np.asarray(it["vision"], dtype=np.float32)
            masks = {"text": np.asarray(it["text_bert"], dtype=np.int64)[1].astype(bool),
                     "audio": M.signal_mask(audio[None])[0],
                     "vision": M.signal_mask(vision[None])[0]}
            feats = {"text": np.asarray(it["text"], dtype=np.float32),
                     "audio": audio, "vision": vision}
            res = probe.explain(feats, masks)
            mass = res["modality_mass"]
            total = sum(mass.values()) or 1.0
            out.append({"text": np.asarray(res["importance"]["text"], dtype=np.float64),
                        "audio": np.asarray(res["importance"]["audio"], dtype=np.float64),
                        "vision": np.asarray(res["importance"]["vision"], dtype=np.float64),
                        "masks": masks,
                        "main_modality": max(mass, key=mass.get),
                        "weight_text": mass["text"] / total})
    finally:
        probe.close()
    return out


def main() -> int:
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    missing = [k for k, p in CKPTS.items() if not p.is_file()]
    if missing:
        logger.error("缺少种子权重：%s（先训练：GMCM_SEED=<s> GMCM_Q3_TAG=_s<s> "
                     "python code/q3/t1_noaug_trunk.py）", missing)
        return 1
    items = load_a4_aligned()
    logger.info("附件4 样本 %d 条；种子 %s", len(items), list(CKPTS))

    per_model: Dict[str, List[Dict[str, Any]]] = {
        k: importance_for(p, items) for k, p in CKPTS.items()}

    rows: List[Dict[str, Any]] = []
    for (ka, kb) in itertools.combinations(CKPTS, 2):
        ra, rb = per_model[ka], per_model[kb]
        for m in C.MODALITIES:
            taus, ovl = [], []
            for ia, ib in zip(ra, rb):
                # 有效掩码两模型相同（同一份样本数据），取 text 的掩码或音/视的信号掩码
                va = ia["masks"][m]
                taus.append(kendall_tau(ia[m][va], ib[m][va]))
                ovl.append(topk_overlap(ia[m], ib[m], va, TOPK))
            rows.append({"pair": f"{ka}-{kb}", "modality": m, "metric": "kendall_tau",
                         "mean": round(float(np.nanmean(taus)), 4),
                         "sd": round(float(np.nanstd(taus)), 4), "n": len(taus)})
            rows.append({"pair": f"{ka}-{kb}", "modality": m, "metric": f"top{TOPK}_overlap",
                         "mean": round(float(np.nanmean(ovl)), 4),
                         "sd": round(float(np.nanstd(ovl)), 4), "n": len(ovl)})
        agree = np.mean([ra[i]["main_modality"] == rb[i]["main_modality"]
                         for i in range(len(ra))])
        wt_corr = np.corrcoef([r["weight_text"] for r in ra],
                              [r["weight_text"] for r in rb])[0, 1]
        rows.append({"pair": f"{ka}-{kb}", "modality": "modality_level", "metric": "argmax_agree",
                     "mean": round(float(agree), 4), "sd": float("nan"), "n": len(ra)})
        rows.append({"pair": f"{ka}-{kb}", "modality": "modality_level",
                     "metric": "weight_text_pearson",
                     "mean": round(float(wt_corr), 4), "sd": float("nan"), "n": len(ra)})
        logger.info("[%s-%s] 模态级 argmax 一致率=%.3f | weight_text r=%.3f",
                    ka, kb, agree, wt_corr)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 汇总（跨种子对取均值）
    # groupby 双键会得到元组键，JSON 无法序列化 → 转成 "modality/metric" 字符串键
    agg = {f"{m}/{k}": round(v, 4) for (m, k), v in
           df.groupby(["modality", "metric"])["mean"].mean().round(4).to_dict().items()}
    logger.info("跨种子对汇总：%s", json.dumps(agg, ensure_ascii=False))
    (OUT_JSON).write_text(json.dumps({
        "seeds": list(CKPTS), "n_samples": len(items), "topk": TOPK,
        "random_baseline": {"kendall_tau_mean": 0.0,
                            "kendall_tau_95ci_halfwidth": 0.24,
                            "topk_overlap_mean": round(TOPK / float(50), 4)},  # 两个随机 top-5 的期望重合率 = k/n = 0.1
        "per_pair": rows, "aggregate": agg,
        "note": "τ/top-k 重合率显著高于随机基线（τ 0±0.24、top5 重合率 0.1）即认为解释跨种子稳定",
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("产出 → %s / %s", OUT_JSON.name, OUT_CSV.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
