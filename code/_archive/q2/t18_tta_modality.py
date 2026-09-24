"""Q2-T18 推理期模态子集投票（TTA）：借鉴 IJCAI 2026 "Decision Drift" 的决策级对齐思想。

思路（零训练成本）：模型在训练时已见过"音/视觉整段缺失"（缺失增强），因此推理时可对
**同一模型**分别在前景完整、丢音频、丢视觉、丢音+视四种输入上预测，再对软概率与回归值
平均（决策级投票）。若各子集预测互补，投票可降低单次决策的方差；若模型严重依赖文本
（我们的消融已显示 A/AV 缺失几乎不损性能），投票可能收益很小甚至有害——两种可能都要用
数据回答，故本脚本同时输出"逐子集单跑"与"投票平均"的结果作为对照。

注意：训练期文本从未被注入缺失（`inject_missing` 只改 audio/vision），故文本子集不参与投票，
避免用分布外输入做 TTA。

产出：output/q2/t18_tta_metrics.json + tables/t18_tta_metrics.csv + 控制台表格
运行：python code/q2/t18_tta_modality.py            # 默认用 t8 云端权重（seed 42）
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402
from t0_data import load_a2  # noqa: E402
from t8_finetune_mm import build_arrays, encode_text_hidden  # noqa: E402
from t17_variant_gpu import MultiModalFTX, predict_mm_prob  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("t18_tta")

CKPT = Path(os.environ.get("GMCM_T18_CKPT", str(C.OUT_DIR / "cloud" / "final" / "q2" / "mat_mm_ft.pt")))
DROP_SETS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("complete", ()),
    ("drop_audio", ("audio",)),
    ("drop_vision", ("vision",)),
    ("drop_av", ("audio", "vision")),
)
TTA_MEMBERS = ("complete", "drop_audio", "drop_vision", "drop_av")


def build_view(valid: Dict[str, Any], drops: Tuple[str, ...]) -> Dict[str, Any]:
    """构造一个"整段丢弃指定模态"的输入视图（特征置零 + 掩码置 False）。"""
    view: Dict[str, Any] = {
        "input_ids": valid["input_ids"], "attn": valid["attn"],
        "audio": valid["audio"].copy(), "vision": valid["vision"].copy(),
        "masks": {m: valid["masks"][m].copy() for m in C.MODALITIES},
    }
    for m in drops:
        view[m] = view[m] * 0.0
        view["masks"][m] = np.zeros_like(view["masks"][m], dtype=bool)
    return view


def main() -> int:
    if not CKPT.is_file():
        logger.error("权重不存在：%s（可用 GMCM_T18_CKPT 指定）", CKPT)
        return 1
    S.set_seed(C.SEED)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    va = build_arrays(a2["valid"])
    logger.info("验证集 %d 条；权重 %s", va["input_ids"].shape[0], CKPT.name)

    model = MultiModalFTX(C.BERT_DIR, use_uni=False, use_recon=False)
    state = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(state)
    logger.info("权重加载完成")

    text = encode_text_hidden(model, va["input_ids"], va["attn"])   # 文本表示一次算好复用
    rows: List[Dict[str, Any]] = []
    store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, drops in DROP_SETS:
        pred = predict_mm_prob(model, build_view(va, drops), text=text)
        met = S.compute_metrics(pred["reg"], pred["cls_prob"].argmax(-1), va["reg"], va["cls"])
        rows.append({"config": name, "kind": "single", **met})
        store[name] = (pred["reg"], pred["cls_prob"])
        logger.info("%-12s acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f pearson=%.4f",
                    name, met["acc"], met["f1_macro"], met["f1_weighted"], met["mae"], met["pearson"])

    # 投票：先四成员等权，再剔除表现最差子集（若某子集显著有害）
    for k in (2, 3, 4):
        for combo in itertools.combinations(TTA_MEMBERS, k):
            reg = np.mean([store[c][0] for c in combo], axis=0)
            prob = np.mean([store[c][1] for c in combo], axis=0)
            met = S.compute_metrics(reg, prob.argmax(1), va["reg"], va["cls"])
            rows.append({"config": "+".join(combo), "kind": "vote", **met})

    df = pd.DataFrame(rows)
    df.to_csv(C.TABLE_DIR / "t18_tta_metrics.csv", index=False, encoding="utf-8-sig")
    best_acc = df.loc[df["acc"].idxmax()]
    best_corr = df.loc[df["pearson"].idxmax()]
    out = {
        "ckpt": str(CKPT), "n_valid": int(va["input_ids"].shape[0]),
        "rows": df.to_dict(orient="records"),
        "best_acc": {"config": best_acc["config"], "acc": float(best_acc["acc"])},
        "best_corr": {"config": best_corr["config"], "pearson": float(best_corr["pearson"])},
    }
    (C.OUT_DIR / "t18_tta_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("投票结果（按 Acc 降序）:\n%s",
                df.sort_values("acc", ascending=False).head(8).to_string(index=False))
    logger.info("最佳 Acc: %s (%.4f) | 最佳 Corr: %s (%.4f)",
                best_acc["config"], best_acc["acc"], best_corr["config"], best_corr["pearson"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
