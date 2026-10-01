"""Q1-T9：附件1（100 条）与附件2（4850 条）归属关系严格核验。

背景：原 t7 的"宽松匹配"采用子串包含判据（k in t or t in k），
实测会把大量互不相关的样本匹配到同一条附件2 样本（假阳性），
不足以支撑"哪些附件1 样本来自附件2"的严谨结论。本脚本用逐级严格判据重做。

判据（由强到弱，各级独立计数、互不叠加）：
  L1 样本 id 精确匹配   video_id$_$clip_id 完全相等（无歧义）
  L2 视频级匹配         video_id 相同、clip_id 编号体系可能不同（说明来自同一原始视频）
  L3 文本完全匹配       raw_text 归一化后完全相等（唯一命中才算可靠）
  L4 文本强相似         token Jaccard >= JACCARD_MIN 且两侧 token 数 >= MIN_TOKENS
                        （双重阈值用于排除"短文本包含"造成的假阳性）

产物：output/q1/tables/t9_a2_membership.csv（逐样本明细）+ 控制台汇总
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

CLEAN_RE = re.compile(r"[^a-z0-9 ]+")
JACCARD_MIN = 0.9     # 文本强相似阈值
MIN_TOKENS = 3        # 参与相似匹配的最小词数（防短文本假阳性）
SPLITS = ("train", "valid", "test")


def norm_text(s: Any) -> str:
    """归一化：转小写、非字母数字转空格、折叠空白。"""
    return re.sub(r"\s+", " ", CLEAN_RE.sub(" ", str(s).lower())).strip()


def token_set(s: str) -> Set[str]:
    return set(s.split())


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_a1() -> pd.DataFrame:
    """附件1 标注表 → 加 id 与归一化文本列。"""
    df = pd.read_excel(C.LABEL_100)
    df["video_id"] = df["video_id"].astype(str).str.strip()
    df["clip_id"] = df["clip_id"].astype(str).str.strip()
    df["id"] = df["video_id"] + "$_$" + df["clip_id"]
    df["norm"] = df["text"].map(norm_text)
    return df


def load_a2() -> Tuple[pd.DataFrame, str]:
    """附件2 全部分划的 (a2_id, split, raw_text, norm)，返回 (表, 文本来源字段名)。"""
    with C.A2_ALIGNED.open("rb") as fh:
        d2: Dict[str, Any] = pickle.load(fh)

    text_key = ""
    for cand in ("raw_text", "text"):
        if cand in d2[SPLITS[0]] and cand == "raw_text":
            text_key = cand
            break
    rows: List[Dict[str, Any]] = []
    for split in SPLITS:
        if split not in d2:
            continue
        blk = d2[split]
        ids = [str(x) for x in blk["id"]]
        if text_key:
            texts = [str(t) for t in blk[text_key]]
        else:
            texts = [""] * len(ids)
        for sid, t in zip(ids, texts):
            rows.append({"a2_id": sid, "split": split, "raw_text": t, "norm": norm_text(t)})
    return pd.DataFrame(rows), text_key


def match_levels(a1: pd.DataFrame, a2: pd.DataFrame) -> pd.DataFrame:
    """逐样本执行 L1~L4 判据。"""
    a2_ids: Set[str] = set(a2["a2_id"])
    by_video: Dict[str, List[str]] = {}
    by_norm: Dict[str, List[str]] = {}
    a2_tokens: List[Tuple[str, Set[str]]] = []
    for r in a2.itertuples():
        by_video.setdefault(r.a2_id.split("$_$")[0], []).append(r.a2_id)
        if r.norm:
            by_norm.setdefault(r.norm, []).append(r.a2_id)
            a2_tokens.append((r.a2_id, token_set(r.norm)))

    recs: List[Dict[str, Any]] = []
    for r in a1.itertuples():
        vid = r.id.split("$_$")[0]
        qt = token_set(r.norm)
        rec: Dict[str, Any] = {
            "id": r.id, "video_id": vid, "n_words": len(qt),
            "L1_id_exact": r.id in a2_ids,
        }
        hits2 = by_video.get(vid, [])
        rec["L2_video"] = len(hits2) > 0
        rec["L2_n"] = len(hits2)

        hits3 = by_norm.get(r.norm, []) if r.norm else []
        rec["L3_text_exact"] = len(hits3) > 0
        rec["L3_n"] = len(hits3)
        rec["L3_ambiguous"] = len(hits3) > 1
        rec["L3_a2_id"] = hits3[0] if hits3 else ""

        best_id, best_j = "", 0.0
        if len(qt) >= MIN_TOKENS:
            for aid, ts in a2_tokens:
                if len(ts) < MIN_TOKENS:
                    continue
                j = jaccard(qt, ts)
                if j > best_j:
                    best_j, best_id = j, aid
        rec["L4_jaccard_max"] = round(best_j, 4)
        rec["L4_a2_id"] = best_id
        rec["L4_text_similar"] = best_j >= JACCARD_MIN
        recs.append(rec)
    return pd.DataFrame(recs)


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a1 = load_a1()
    a2, text_key = load_a2()
    print(f"[附件1] 样本数 n={len(a1)}；[附件2] 样本数 n={len(a2)}（train/valid/test 全量）")
    if not text_key:
        print("!! 附件2 未找到 raw_text 字段，L3/L4 无法执行")
    else:
        print(f"[附件2] 文本匹配使用字段：{text_key}")

    df = match_levels(a1, a2)
    out_csv = C.TABLE_DIR / "t9_a2_membership.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n=== 归属核验结果（各级独立计数）===")
    levels = [
        ("L1 样本 id 精确匹配", "L1_id_exact"),
        ("L2 video_id 级匹配", "L2_video"),
        ("L3 文本完全匹配", "L3_text_exact"),
        ("L4 文本强相似(Jaccard>=0.9)", "L4_text_similar"),
    ]
    for label, col in levels:
        n = int(df[col].sum())
        print(f"  {label:32s} {n:3d}/100")

    print(f"\n  L3 命中中一对多的歧义样本数：{int(df['L3_ambiguous'].sum())}")
    unmatched = df[~df["L3_text_exact"]]
    print(f"  L3 未命中样本数：{len(unmatched)}")

    # 逐样本明细（仅列关键字段）
    cols = ["id", "n_words", "L1_id_exact", "L2_video", "L3_text_exact",
            "L3_ambiguous", "L3_a2_id", "L4_jaccard_max", "L4_text_similar"]
    print("\n=== 前 15 行明细 ===")
    print(df[cols].head(15).to_string(index=False))
    print(f"\n明细 → {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
