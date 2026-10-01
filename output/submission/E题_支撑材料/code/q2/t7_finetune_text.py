"""Q2-T7 文本塔微调试点：冻特征 vs 端到端微调 BERT（仅文本）。

**为什么只做文本塔**：调研（`reports/LITERATURE_BENCHMARK_SURVEY.md`）显示，
MSA 上最大的单点收益来自"把文本塔从预提取冻结特征换成端到端微调 BERT"
（MAG-BERT, ACL 2020：MOSI Corr 0.711→0.782、MAE 0.861→0.739）。
本脚本用**我们自己的 3395 条训练集**量出该收益，替代文献推测，并决定是否扩到多模态。

设计（与 Q2 主干保持可比）：
  - 输入：附件2 `text_bert`（input_ids / attention_mask），与 Q2 完全同一批样本、同一划分；
  - 结构：BERT-base → 掩码均值池化 → Linear(768→128)+GELU → 分类头(3) + 回归头(1)，
    即把 Q2 的文本编码器换成可训练 BERT，池化与双头口径不变；
  - 损失：0.5·CE(3 类) + 1.0·MSE(回归)，与 Q2 一致；
  - 早停：按验证 Acc（PATIENCE 轮），最优权重回滚。
**注意**：本试点只验证"文本塔微调值多少"，不涉及缺失增强；多模态联合微调需另做。

产出：`output/q2/t7_finetune_text_metrics.json`、`output/q2/tables/t7_finetune_text_history.csv`
运行：python code/q2/t7_finetune_text.py
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_smoke as S  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_mat import count_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t7_finetune")


class TextFT(nn.Module):
    """BERT-base → 掩码均值池化 → 128 维瓶颈 → 分类/回归双头。"""

    def __init__(self, bert_dir: Path, bottleneck: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        from transformers import AutoModel

        self.bert = AutoModel.from_pretrained(str(bert_dir))
        hidden = int(self.bert.config.hidden_size)
        self.proj = nn.Linear(hidden, bottleneck)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(bottleneck, C.N_CLASSES)
        self.reg = nn.Linear(bottleneck, 1)

    def forward(self, input_ids: torch.Tensor, attn: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.bert(input_ids=input_ids, attention_mask=attn).last_hidden_state
        v = attn.unsqueeze(-1).to(h.dtype)
        pooled = (h * v).sum(1) / v.sum(1).clamp(min=1.0)
        z = self.drop(F.gelu(self.proj(pooled)))
        return {"cls": self.cls(z), "reg": self.reg(z).squeeze(-1)}


def make_optimizer(model: TextFT) -> torch.optim.Optimizer:
    """BERT 用小学习率、随机初始化的瓶颈/双头用大学习率。"""
    bert_ids = {id(p) for p in model.bert.parameters()}
    enc = [p for p in model.parameters() if id(p) in bert_ids]
    head = [p for p in model.parameters() if id(p) not in bert_ids]
    return torch.optim.AdamW([
        {"params": enc, "lr": C.FT_LR},
        {"params": head, "lr": C.FT_HEAD_LR},
    ], weight_decay=0.01)


def lr_lambda(step: int, total: int) -> float:
    """线性 warmup + 线性衰减。"""
    warm = max(int(total * C.FT_WARMUP_RATIO), 1)
    if step < warm:
        return step / warm
    return max((total - step) / max(total - warm, 1), 0.0)


def evaluate(model: TextFT, ids: torch.Tensor, attn: torch.Tensor,
             cls: np.ndarray, reg: np.ndarray) -> Dict[str, float]:
    """验证集评估（复用 Q2 的指标口径；gold 以 numpy 传入，避免 torch bool 参与指标计算）。"""
    model.eval()
    preds_cls: List[np.ndarray] = []
    preds_reg: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, ids.shape[0], C.EVAL_BATCH_SIZE):
            out = model(ids[i:i + C.EVAL_BATCH_SIZE], attn[i:i + C.EVAL_BATCH_SIZE])
            preds_cls.append(out["cls"].argmax(-1).numpy())
            preds_reg.append(out["reg"].numpy())
    return S.compute_metrics(np.concatenate(preds_reg), np.concatenate(preds_cls), reg, cls)


def train(tr: Dict[str, Any], va: Dict[str, Any]) -> Dict[str, Any]:
    """微调主循环（早停 + 最优权重回滚）。"""
    t0 = time.time()
    torch.manual_seed(C.SEED)
    model = TextFT(C.BERT_DIR)
    logger.info("可训练参数 %.1fM / 总参数 %.1fM", 
                sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
                count_params(model) / 1e6)
    opt = make_optimizer(model)
    ids, attn = tr["input_ids"], tr["attention_mask"]
    n = ids.shape[0]
    steps_per_epoch = math.ceil(n / C.FT_BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, steps_per_epoch * C.FT_EPOCHS))

    best = {"acc": -1.0, "epoch": 0, "state": None, "metrics": {}}
    history: List[Dict[str, Any]] = []
    bad = 0
    for ep in range(1, C.FT_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        run = 0.0
        for it in range(steps_per_epoch):
            sel = perm[it * C.FT_BATCH:(it + 1) * C.FT_BATCH]
            out = model(ids[sel], attn[sel])
            loss = (0.5 * F.cross_entropy(out["cls"], tr["cls"][sel])
                    + F.mse_loss(out["reg"], tr["reg"][sel]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), C.FT_GRAD_CLIP)
            opt.step()
            sched.step()
            run += float(loss.item())
        met = evaluate(model, va["input_ids"], va["attention_mask"],
                       va["cls"].numpy(), va["reg"].numpy())
        history.append({"epoch": ep, "train_loss": round(run / steps_per_epoch, 4),
                        "seconds": round(time.time() - t0, 1), **met})
        logger.info("epoch %d/%d loss=%.4f | valid acc=%.4f 宏F1=%.4f 加权F1=%.4f "
                    "mae=%.4f pearson=%.4f | %.0fs", ep, C.FT_EPOCHS, run / steps_per_epoch,
                    met["acc"], met["f1_macro"], met["f1_weighted"], met["mae"],
                    met["pearson"], history[-1]["seconds"])
        if met["acc"] > best["acc"]:
            best = {"acc": met["acc"], "epoch": ep, "metrics": met,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= C.FT_PATIENCE:
                logger.info("验证 Acc 连续 %d 轮未提升，早停于第 %d 轮", bad, ep)
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save(model.state_dict(), C.T7_FT_CKPT)
    return {"history": history, "best": {k: v for k, v in best.items() if k != "state"},
            "total_seconds": round(time.time() - t0, 1)}


def build_inputs(split: Dict[str, Any]) -> Dict[str, Any]:
    """从附件2 split 取 BERT 输入（input_ids / attention_mask）。"""
    tb = np.asarray(split["text_bert"], dtype=np.int64)
    out = {"input_ids": torch.as_tensor(tb[:, 0, :], dtype=torch.long),
           "attention_mask": torch.as_tensor(tb[:, 1, :], dtype=torch.long),
           "cls": torch.as_tensor(split["cls"], dtype=torch.long),
           "reg": torch.as_tensor(split["reg"], dtype=torch.float32)}
    return out


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    tr, va = build_inputs(a2_split_to_arrays(a2["train"])), build_inputs(a2_split_to_arrays(a2["valid"]))
    logger.info("训练 %d 条 / 验证 %d 条；BERT 来自 %s", tr["input_ids"].shape[0],
                va["input_ids"].shape[0], C.BERT_DIR.name)
    logger.info("输入样例前 6 个 token id（应含 [CLS]=101）: %s",
                tr["input_ids"][0, :6].tolist())

    res = train(tr, va)
    maj = int(np.bincount(tr["cls"].numpy(), minlength=C.N_CLASSES).argmax())
    res["trivial_baseline"] = {
        "majority_class": C.CLASS_NAMES[maj],
        "acc": float((va["cls"].numpy() == maj).mean()),
        "mae_mean_pred": float(np.abs(va["reg"].numpy()
                                     - tr["reg"].numpy().mean()).mean()),
    }
    res["train_size"], res["valid_size"] = int(tr["input_ids"].shape[0]), int(va["input_ids"].shape[0])
    C.T7_FT_METRICS.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str),
                               encoding="utf-8")
    pd.DataFrame(res["history"]).to_csv(C.T7_FT_LOG_CSV, index=False, encoding="utf-8-sig")
    b = res["best"]["metrics"]
    logger.info("最优轮=%d acc=%.4f 宏F1=%.4f 加权F1=%.4f mae=%.4f pearson=%.4f；总耗时 %.1fs",
                res["best"]["epoch"], b["acc"], b["f1_macro"], b["f1_weighted"], b["mae"],
                b["pearson"], res["total_seconds"])
    logger.info("产出 → %s / %s", C.T7_FT_METRICS, C.T7_FT_LOG_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
