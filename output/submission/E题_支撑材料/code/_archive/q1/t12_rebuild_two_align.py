"""Q1 补充：重建典型样本绘图所需的最小中间产物（供时序对齐图重绘）。

背景
----
`output/q1/work/` 是可重建的中间产物目录（抽轨波形 / 词表 / CTC 对齐结果），
此前为缩小体积已整目录删除；而"三模态时序对齐图"需要其中的
`work/audio/*.wav`（波形）、`work/text/*.npz`（词表）、`work/aligned/*.npz`（CTC 词区间）。

本脚本**只为 2 个典型样本**重建这三样，不走 OpenFace / openSMILE 全量管线，
也**不改写任何交付物**（`features/`、`tables/`、汇总 CSV、README 全部不动）。

产出：output/q1/work/{audio,text,aligned}/<safe>.{wav,npz} 与 work/t12_rebuild_status.csv
运行：python code/q1/t12_rebuild_two_align.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t3_extract_audio as T3  # noqa: E402
import t5_extract_text as T5  # noqa: E402
import t6_align as T6  # noqa: E402
import t8_summary as T8  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t12_rebuild")


def load_models() -> Tuple[Any, Any, Any, Dict[str, int]]:
    """加载 BERT（词表）与 wav2vec2（CTC 对齐）本地权重。"""
    import torch
    from transformers import AutoModel, AutoTokenizer, Wav2Vec2ForCTC

    tok = AutoTokenizer.from_pretrained(str(C.BERT_DIR), use_fast=True)
    bert = AutoModel.from_pretrained(str(C.BERT_DIR)).eval()
    torch.set_grad_enabled(False)
    vocab = json.loads((C.WAV2VEC_DIR / "vocab.json").read_text(encoding="utf-8"))
    char_to_idx = {ch: i for ch, i in vocab.items() if len(ch) == 1 and ch != "|"}
    char_to_idx[" "] = vocab["|"]
    w2v = Wav2Vec2ForCTC.from_pretrained(str(C.WAV2VEC_DIR)).eval()
    logger.info("模型加载完成：BERT 词表 + wav2vec2（可对齐字符 %d）", len(char_to_idx))
    return tok, bert, w2v, char_to_idx


def rebuild_one(row: Dict[str, Any], tok: Any, bert: Any, w2v: Any,
                char_to_idx: Dict[str, int]) -> Dict[str, Any]:
    """为单个样本重建 wav / 词表 / CTC 词区间三件套。"""
    sid = str(row["id"])
    safe = sid.replace("$_$", "__")
    t0 = time.time()
    wav = C.WORK_DIR / "audio" / f"{safe}.wav"
    if not wav.is_file():
        T3.decode_to_wav(Path(str(row["mp4_path"])), wav)

    rec = T5.extract_one(row, tok, bert)
    if rec["status"] != "ok":
        raise RuntimeError(f"文本提取失败：{rec['error']}")

    tx = T6.load_npz(f"text/{safe}.npz")
    align_words = [str(w) for w in tx["align_words"]]
    targets: List[int] = []
    char_counts: List[int] = []
    for w in align_words:
        idxs = [char_to_idx[ch] for ch in w.upper() if ch in char_to_idx]
        char_counts.append(len(idxs))
        targets.extend(idxs)

    sig, sr = T6.load_wav(sid)
    duration = float(len(sig) / sr)
    log_probs = T6.compute_log_probs(sig, w2v)
    text_path = T6.viterbi_ctc(log_probs, targets)
    if text_path is None:
        method = "uniform_fallback"
        spans = T6.uniform_fallback_spans(char_counts, duration)
        logger.warning("[兜底] %s CTC 对齐失败，改用按字符数均匀分配", sid)
    else:
        method = "ctc"
        spans = T6.word_time_spans(text_path, char_counts)
    spans = T6.fill_missing_spans(spans, duration)

    taus = (np.arange(C.MAX_POS) + 0.5) * duration / C.MAX_POS
    out = C.WORK_DIR / "aligned" / f"{safe}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        word_spans=np.array([[s if not np.isnan(s) else -1.0,
                              e if not np.isnan(e) else -1.0] for s, e in spans],
                            dtype=np.float32),
        taus=taus.astype(np.float32), duration=np.float32(duration),
    )
    return {"id": sid, "align_method": method, "n_words": len(align_words),
            "duration_sec": round(duration, 3), "elapsed_sec": round(time.time() - t0, 2)}


def main() -> int:
    man = pd.read_csv(C.OUT_DIR / "manifest.csv")
    wide = pd.read_csv(C.OUT_DIR / "q1_summary_wide.csv")
    picks = T8.pick_representatives(man, wide)
    logger.info("典型样本索引：%s", picks)

    tok, bert, w2v, char_to_idx = load_models()
    records: List[Dict[str, Any]] = []
    for k in picks:
        rec = rebuild_one(man.iloc[k].to_dict(), tok, bert, w2v, char_to_idx)
        records.append(rec)
        logger.info("重建完成 %d/%d：%s（%s，%d 词，耗时 %.2f s）", len(records), len(picks),
                    rec["id"], rec["align_method"], rec["n_words"], rec["elapsed_sec"])
    pd.DataFrame(records).to_csv(C.WORK_DIR / "t12_rebuild_status.csv",
                                 index=False, encoding="utf-8-sig")
    logger.info("状态表 → %s", C.WORK_DIR / "t12_rebuild_status.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
