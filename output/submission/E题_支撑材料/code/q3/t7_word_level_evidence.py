"""Q3-T7 词级证据映射：把 50 位置的 token 级证据聚合到**原始文本的词**上。

**为什么需要**：赛题第四章 4.(2) 要求"关键证据需可对应至**原始文本片段**"，而当前解释卡的
文本证据是 BERT **子词**（如 "ter"+"rible"），导致情感词典内容词重合率仅 6.8%
（`t4_perturbation.lexicon_overlap`）。子词切片对人不友好，也无法直接对应原句词。

**做法**：用 fast tokenizer 的 `return_offsets_mapping` 取每个 token 的字符区间，
把归因重要度按**最大值池化**聚合到该 token 所属的空白分隔词上（max 池化是词级证据的标准做法：
一个词只要有一个强子词即算强证据）。再按词级分数取 top-k，输出"word#weight"格式，
并用与 t4 **完全相同**的词典口径（SENTIMENT_WORDS / STOPWORDS）对比重合率。

**口径一致性保障**：重算归因前先校验 `tok(raw_text)` 的 input_ids 与附件4 的 text_bert[0]
逐位一致（防止分词版本漂移）；不一致则跳过该样本并告警。

产出：output/q3/q3_predictions_explanations_wordlevel.csv（在原解释卡上追加/替换词级证据列）、
      output/q3/q3_word_level_summary.json（新旧重合率对比）
运行：python code/q3/t7_word_level_evidence.py
"""

from __future__ import annotations

import json
import logging
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))   # config/t0_data/t2_attribution 在 q2
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
from t0_data import load_a4_aligned  # noqa: E402
from t2_attribution import Attributor, load_trunk  # noqa: E402
from t3_explain_a4 import tokenizer_load  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_wordlevel")

OLD_CSV = C.Q3_EXPLAIN_CSV
NEW_CSV = C.Q3_OUT_DIR / "q3_predictions_explanations_wordlevel.csv"
SUMMARY_JSON = C.Q3_OUT_DIR / "q3_word_level_summary.json"
TOPK = C.Q3_TOPK_TEXT


def word_spans(text: str) -> List[Tuple[str, int, int]]:
    """空白分词并返回每个词的 (词, 起始字符, 结束字符)。"""
    out: List[Tuple[str, int, int]] = []
    i = 0
    for w in text.split():
        j = text.find(w, i)
        if j < 0:
            j = i
        out.append((w, j, j + len(w)))
        i = j + len(w)
    return out


def token_to_word(offsets: List[Tuple[int, int]], spans: List[Tuple[str, int, int]]) -> List[int]:
    """把每个 token 的字符区间映射到空白词下标（无归属返回 -1，如 [CLS]/[SEP]）。"""
    out: List[int] = []
    wi = 0
    for (s, e) in offsets:
        if e <= s:                                   # 特殊 token
            out.append(-1)
            continue
        while wi < len(spans) and spans[wi][2] <= s:  # 快进到包含该 token 的词
            wi += 1
        if wi < len(spans) and s < spans[wi][2] and e > spans[wi][1]:
            out.append(wi)
        else:
            out.append(-1)
    return out


def clean_word(w: str) -> str:
    """剥离首尾标点（含弯引号/省略号）后小写——空白分词会把标点粘在词尾（"low."、"simple,"），
    不剥离会污染词典匹配。"""
    return w.strip(string.punctuation + "’‘“”…–—").lower()


def lexicon_overlap(evidence_lists: List[List[str]]) -> Dict[str, Any]:
    """与 t4_perturbation.lexicon_overlap 相同的口径（词列表输入，避免重复实现漂移）。"""
    vocab = set(C.SENTIMENT_WORDS)
    stops = set(C.STOPWORDS)
    hit_all = total_all = 0
    hit_cnt = total_cnt = 0
    per_sample: List[float] = []
    for words in evidence_lists:
        words = [clean_word(w) for w in words if w.strip()]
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
        "n_content_words": int(total_cnt),
    }


def main() -> int:
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    old_df = pd.read_csv(OLD_CSV, dtype={"id": str})
    items = load_a4_aligned()
    tok = tokenizer_load()
    model = load_trunk()
    probe = Attributor(model)

    old_overlap = lexicon_overlap(
        [[w.split("#")[0].strip().lower() for w in str(t).split("|") if w.strip()]
         for t in old_df["evidence_text"].fillna("")])

    word_rows: List[Dict[str, Any]] = []
    new_lists: List[List[str]] = []
    content_lists: List[List[str]] = []
    skipped = 0
    try:
        for it, (_, old_row) in zip(items, old_df.iterrows()):
            raw = str(it["raw_text"])
            tb = np.asarray(it["text_bert"], dtype=np.int64)
            masks = {"text": tb[1].astype(bool),
                     "audio": M.signal_mask(np.asarray(it["audio"], dtype=np.float32)[None])[0],
                     "vision": M.signal_mask(np.asarray(it["vision"], dtype=np.float32)[None])[0]}
            feats = {"text": np.asarray(it["text"], dtype=np.float32),
                     "audio": np.asarray(it["audio"], dtype=np.float32),
                     "vision": np.asarray(it["vision"], dtype=np.float32)}
            enc = tok(raw_text := raw, return_offsets_mapping=True,
                      add_special_tokens=True)
            ids_ref = np.asarray(enc["input_ids"], dtype=np.int64)
            n_valid = int(masks["text"].sum())
            if not np.array_equal(ids_ref[:n_valid], tb[0][:n_valid]):
                logger.warning("[%s] 分词不一致，跳过（检查 tokenizer 版本）", it["id"])
                skipped += 1
                continue
            res = probe.explain(feats, masks)
            imp = np.asarray(res["importance"]["text"], dtype=np.float64)

            spans = word_spans(raw)
            offsets = enc["offset_mapping"][:len(imp)]
            word_idx = token_to_word(offsets, spans)
            word_score = np.zeros(len(spans))
            for i in np.where(masks["text"])[0]:
                j = word_idx[i] if i < len(word_idx) else -1
                if j >= 0:
                    word_score[j] = max(word_score[j], imp[i])
            # 两种选词口径：
            #   raw     = 纯分数 top-k（与旧 token 级可比）
            #   content = 过滤功能词后的 top-k（**否定词 not/no 保留**——它们是情感反转的关键证据）
            # 解释卡面向人工复核，content 口径才是"可对应至原始文本片段"的本意。
            order = np.argsort(-word_score)
            picked = [(spans[j][0], float(word_score[j])) for j in order if word_score[j] > 0]
            picked_content = [(w, wgt) for w, wgt in picked
                              if clean_word(w) not in set(C.STOPWORDS)
                              or clean_word(w) in set(C.SENTIMENT_WORDS)][:TOPK]
            total = sum(w for _, w in picked) or 1.0
            words_out = [f"{clean_word(w) or w}#{wgt / total:.2f}" for w, wgt in picked]
            words_content = [f"{clean_word(w) or w}#{wgt / total:.2f}"
                             for w, wgt in picked_content]
            new_lists.append([w.split("#")[0].lower() for w in words_out])
            content_lists.append([w.split("#")[0].lower() for w in words_content])

            row = dict(old_row)
            row["evidence_text_words"] = " | ".join(words_out)
            row["evidence_text_words_content"] = " | ".join(words_content)
            row["top_text_words"] = ";".join(w for w, _ in picked)
            row["top_text_words_content"] = ";".join(w for w, _ in picked_content)
            # 保留 token 级旧证据列（改名以示区分）
            row["evidence_text_tokenlevel"] = old_row["evidence_text"]
            row["n_words"] = len(spans)
            word_rows.append(row)
            logger.info("[%s] 词级证据: %s", it["id"], " | ".join(words_out[:4]))
    finally:
        probe.close()

    if skipped:
        logger.warning("共 %d 条样本因分词不一致被跳过", skipped)
    new_df = pd.DataFrame(word_rows)
    new_df.to_csv(NEW_CSV, index=False, encoding="utf-8-sig")
    new_overlap = lexicon_overlap(new_lists)
    content_overlap = lexicon_overlap(content_lists)

    summary = {
        "n_samples": int(len(new_df)), "skipped_tokenizer_mismatch": int(skipped),
        "topk": TOPK, "aggregation": "max-pooling over subword tokens per whitespace word",
        "lexicon_old_tokenlevel": old_overlap,
        "lexicon_new_wordlevel": new_overlap,
        "lexicon_new_wordlevel_content_filtered": content_overlap,
        "improvement_content_word_overlap": round(
            content_overlap["content_word_overlap"] - old_overlap["content_word_overlap"], 4),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    logger.info("词典重合率（内容词）: token 级 %.4f → 词级raw %.4f → 词级content-filtered %.4f"
                "（相对旧口径 %+.4f）",
                old_overlap["content_word_overlap"], new_overlap["content_word_overlap"],
                content_overlap["content_word_overlap"],
                summary["improvement_content_word_overlap"])
    logger.info("产出 → %s / %s", NEW_CSV.name, SUMMARY_JSON.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
