"""Q1-T5：文本模态特征提取（bert-base-uncased 冻结前向，768 维）。

关键设计（为与 t6 的 CTC 词级对齐衔接）：
  - 输入文本为赛题 label-100.xlsx 给定的转写文本（不自行 ASR，保证与标签对应）
  - 用 fast tokenizer 的 offset_mapping + word_ids 从原文重建**词序列**，
    使"词"这一对齐单位在文本侧与声学侧完全一致
  - 输出 wordpiece 级特征 (K,768) 及其所属词索引，供 t6 聚合到词级

输出：output/q1/work/text/<sample>.npz
      fields: wp_feats (K,768) f32, wp_word_idx (K,) i32, words (W,) str, n_tokens
      output/q1/tables/t5_text_status.csv
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t5_extract_text")

CLEAN_RE = re.compile(r"[^a-z0-9']")


def reconstruct_words(text: str, offsets: List[Tuple[int, int]], word_ids: List[Any]) -> List[str]:
    """由 offset_mapping + word_ids 从原文重建词序列（不含特殊 token）。"""
    groups: Dict[int, List[int]] = {}
    for span, wid in zip(offsets, word_ids):
        if wid is None:
            continue
        groups.setdefault(wid, []).append(span[0])
        groups[wid].append(span[1])
    words: List[str] = []
    for wid in sorted(groups):
        pos = groups[wid]
        words.append(text[min(pos):max(pos) + 1])
    return words


def normalize_word(w: str) -> str:
    """词归一化为 CTC 对齐用的小写字母数字串（撇号保留，其余符号去除）。"""
    return CLEAN_RE.sub("", w.lower())


def extract_one(row: Dict[str, Any], tok: Any, model: Any) -> Dict[str, Any]:
    import torch

    sid = row["id"]
    safe = sid.replace("$_$", "__")
    out_path = C.WORK_DIR / "text" / f"{safe}.npz"
    rec: Dict[str, Any] = {"id": sid, "status": "ok", "n_words": -1,
                           "n_tokens": -1, "n_align_words": -1, "error": ""}
    try:
        text = str(row["text"]).strip()
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
                  max_length=C.TEXT_MAX_TOKENS, truncation=True, padding=False)
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        word_ids = enc.word_ids(0)
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state[0]

        keep = [i for i, w in enumerate(word_ids) if w is not None]
        if not keep:
            raise ValueError("无有效 wordpiece")
        wp_feats = hidden[keep].numpy().astype(np.float32)
        wp_word_idx = np.array([word_ids[i] for i in keep], dtype=np.int32)

        words = reconstruct_words(text, offsets, word_ids)
        align_words = [normalize_word(w) for w in words]
        n_align = sum(1 for w in align_words if w)
        if n_align == 0:
            raise ValueError("归一化后无可用对齐词")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, wp_feats=wp_feats, wp_word_idx=wp_word_idx,
                            words=np.array(words, dtype=object),
                            align_words=np.array(align_words, dtype=object))
        rec.update(n_words=len(words), n_tokens=int(wp_feats.shape[0]), n_align_words=n_align)
    except (ValueError, KeyError, RuntimeError) as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        logger.error("[失败] %s: %s", sid, rec["error"], exc_info=True)
    return rec


def main() -> int:
    (C.WORK_DIR / "text").mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if not C.BERT_DIR.exists():
        logger.error("BERT 目录不存在: %s（请先运行 t1_fetch_models.py）", C.BERT_DIR)
        return 1

    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(C.BERT_DIR), use_fast=True)
    model = AutoModel.from_pretrained(str(C.BERT_DIR)).eval()
    torch.set_grad_enabled(False)
    logger.info("BERT 加载完成（冻结前向, max_length=%d）", C.TEXT_MAX_TOKENS)

    man = pd.read_csv(C.OUT_DIR / "manifest.csv")
    records: List[Dict[str, Any]] = []
    for i, (_, row) in enumerate(man.iterrows(), 1):
        records.append(extract_one(row.to_dict(), tok, model))
        if i % 25 == 0:
            logger.info("进度 %d/%d", i, len(man))

    st = pd.DataFrame(records)
    st.to_csv(C.TABLE_DIR / "t5_text_status.csv", index=False, encoding="utf-8-sig")
    ok = int((st["status"] == "ok").sum())
    logger.info("文本提取完成 %d/%d", ok, len(st))
    if ok:
        s = st.loc[st["status"] == "ok"]
        logger.info("词数: min=%d 中位=%.0f max=%d", s["n_words"].min(),
                    s["n_words"].median(), s["n_words"].max())
        logger.info("wordpiece 数: min=%d 中位=%.0f max=%d（上限 %d）",
                    s["n_tokens"].min(), s["n_tokens"].median(),
                    s["n_tokens"].max(), C.TEXT_MAX_TOKENS)
        n_trunc = int((s["n_tokens"] >= C.TEXT_MAX_TOKENS).sum())
        logger.info("触及截断上限的样本数: %d", n_trunc)
    if ok < len(st):
        logger.error("失败样本:\n%s", st.loc[st["status"] != "ok", ["id", "error"]].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
