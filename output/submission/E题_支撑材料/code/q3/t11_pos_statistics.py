"""Q3-T11 词级证据的词性统计：把"词典重合率未提升"从否定结果转化为解释性发现。

**动机**（用户改进项 4.3）：t7 的词级映射没有提高情感词典重合率（内容词口径 0.042~0.047），
旧表述停留在"以话题实词为主，已说明局限"。本脚本补一步**词性统计**，把这个否定结果
变成可检验的发现：

  H1：top-5 证据词以**名词（话题载体）**为主，形容词/副词（情感词的典型词性）占比低
      → 自洽解释"为什么情感词典（形容词/动词为主）命中率低"；
  H2：证据词的词性构成与**全句实词的背景构成**存在富集差异（名词富集 / 形容词匮乏）
      → 用 Fisher 精确检验（2×2：某词性 × 是否为证据词）给出 p 值；
  H3：情感词典命中词应集中在形容词/动词 → 佐证词表本身的词性构成。

**方法**：NLTK `averaged_perceptron_tagger_eng`（Penn Treebank 标签集）。
对整句标注后按词形回查证据词的词性（保留上下文，比孤立标注更准）；回查不到的词
（屈折变形等）退化为孤立标注。Penn → 四类映射：名词 NN*／动词 VB*／形容词 JJ*／副词 RB*，
其余（介词/限定词/数词等）归"其他"。

产出：output/q3/tables/t11_pos_statistics.csv、output/q3/t11_pos_summary.json、
      output/q3/figures/fig_q3_pos_distribution.png
运行：python code/q3/t11_pos_statistics.py
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
sys.path.append(str(Path(__file__).resolve().parents[1]))

import academic_style as ST  # noqa: E402
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t11_pos")

ST.apply()

WORDLEVEL_CSV = C.Q3_OUT_DIR / "q3_predictions_explanations_wordlevel.csv"
OUT_CSV = C.Q3_TABLE_DIR / "t11_pos_statistics.csv"
OUT_JSON = C.Q3_OUT_DIR / "t11_pos_summary.json"
OUT_FIG = C.Q3_FIG_DIR / "fig_q3_pos_distribution.png"

POS_CLASSES: Sequence[Tuple[str, str]] = (
    ("名词", ("NN", "NNS", "NNP", "NNPS")),
    ("动词", ("VB", "VBD", "VBG", "VBN", "VBP", "VBZ")),
    ("形容词", ("JJ", "JJR", "JJS")),
    ("副词", ("RB", "RBR", "RBS")),
)
OTHER_CLASS = "其他"
CLASS_ORDER = [cn for cn, _ in POS_CLASSES] + [OTHER_CLASS]
CLASS_COLOR: Dict[str, str] = {
    "名词": ST.COLOR["text"], "动词": ST.COLOR["audio"], "形容词": ST.COLOR["accent"],
    "副词": ST.COLOR["sand"], "其他": ST.COLOR["neutral"],
}
WORD_RE = re.compile(r"^(?P<word>[^#(]+)")
ALPHA_RE = re.compile(r"^[a-z]+$")


# ---------------------------------------------------------------- 工具
def parse_evidence_words(field: str) -> List[str]:
    """解析 `word#位置(权重) | ...` → 词列表（小写）。"""
    out: List[str] = []
    for item in str(field).split("|"):
        m = WORD_RE.match(item.strip())
        if m:
            w = m.group("word").strip().lower()
            if w:
                out.append(w)
    return out


def parse_plain_words(field: str) -> List[str]:
    """解析 `word | word | ...`（t7 的内容词列）→ 词列表（小写）。"""
    return [w.strip().lower() for w in str(field).split("|") if w.strip()]


def penn_to_class(tag: str) -> str:
    for cn, prefixes in POS_CLASSES:
        if tag.startswith(prefixes):
            return cn
    return OTHER_CLASS


def build_pos_lookup(raw_text: str) -> Dict[str, str]:
    """整句标注 → {小写词: 词性类}；孤立词兜底。

    分词用与 t7 一致的空白/字母口径（`re` 抽取字母词），不依赖 punkt；
    标注器仅用 `averaged_perceptron_tagger_eng`。
    """
    try:
        from nltk import pos_tag
    except ImportError as exc:  # pragma: no cover - 环境缺 nltk 时显式报错
        raise RuntimeError("需要 nltk（pip install nltk）与 averaged_perceptron_tagger_eng 数据") from exc
    tokens = re.findall(r"[a-zA-Z']+", raw_text)
    return {w.lower(): penn_to_class(t) for w, t in pos_tag(tokens)}


def word_class(word: str, lookup: Dict[str, str]) -> str:
    if word in lookup:
        return lookup[word]
    try:
        from nltk import pos_tag
        return penn_to_class(pos_tag([word])[0][1])
    except (IndexError, ValueError):
        return OTHER_CLASS


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """2×2 Fisher 精确检验（双侧，超几何）。a=组1目标 b=组1其余 c=组2目标 d=组2其余。"""
    row1, col1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, col1 - (n - row1)), min(row1, col1)

    def log_prob(x: int) -> float:
        # P(X=x) = C(col1,x) C(n-col1, row1-x) / C(n, row1)
        return (math.lgamma(col1 + 1) - math.lgamma(x + 1) - math.lgamma(col1 - x + 1)
                + math.lgamma(n - col1 + 1) - math.lgamma(row1 - x + 1)
                - math.lgamma(n - col1 - row1 + x + 1)
                - (math.lgamma(n + 1) - math.lgamma(row1 + 1) - math.lgamma(n - row1 + 1)))

    p_obs = log_prob(a)
    total = 0.0
    for x in range(lo, hi + 1):
        p = log_prob(x)
        if p <= p_obs + 1e-12:
            total += math.exp(p)
    return min(1.0, total)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    if not WORDLEVEL_CSV.is_file():
        logger.error("缺少 %s（先跑 code/q3/t7_word_level_evidence.py）", WORDLEVEL_CSV)
        return 1
    df = pd.read_csv(WORDLEVEL_CSV, dtype={"id": str})
    stops = set(C.STOPWORDS)
    sentiment = set(C.SENTIMENT_WORDS)

    evidence_all: List[str] = []          # top-5 证据词（含功能词）
    evidence_content: List[str] = []      # 证据词中的内容词
    background_content: List[str] = []    # 全句内容词（背景对照）
    sentiment_hits: List[str] = []        # 证据词中命中情感词典的词
    lookup_cache: Dict[str, Dict[str, str]] = {}

    for row in df.itertuples():
        text = str(row.raw_text)
        if text not in lookup_cache:
            try:
                lookup_cache[text] = build_pos_lookup(text)
            except RuntimeError:
                raise
        lookup = lookup_cache[text]
        ev = parse_evidence_words(row.evidence_text)
        evidence_all.extend(ev)
        ev_content = [w for w in ev if w not in stops]
        evidence_content.extend(ev_content)
        bg = [w.lower() for w in text.split()
              if ALPHA_RE.match(w.lower()) and w.lower() not in stops]
        background_content.extend(bg)
        sentiment_hits.extend(w for w in ev_content if w in sentiment)

    scopes = {
        "证据词(全部)": evidence_all,
        "证据词(内容词)": evidence_content,
        "背景(全句内容词)": background_content,
        "证据词(情感词典命中)": sentiment_hits,
    }
    # 词性回查：同词形同词性（整句标注缓存），OOV 用孤立标注兜底
    all_lookup: Dict[str, str] = {}
    for text in df["raw_text"]:
        all_lookup.update(lookup_cache.get(text, {}))
    rows: List[Dict[str, Any]] = []
    for scope, words in scopes.items():
        cnt = Counter(all_lookup.get(w) or word_class(w, {}) for w in words)
        total = sum(cnt.values())
        for cls in CLASS_ORDER:
            rows.append({"scope": scope, "pos_class": cls, "count": int(cnt.get(cls, 0)),
                         "share": round(cnt.get(cls, 0) / total, 4) if total else 0.0,
                         "n_words": total})
    stat = pd.DataFrame(rows)
    stat.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # 富集检验：内容词口径下，各词性在"证据词"vs"背景实词"中的占比差异（Fisher 双侧）
    ev_cnt = stat[stat.scope == "证据词(内容词)"].set_index("pos_class")["count"].to_dict()
    bg_cnt = stat[stat.scope == "背景(全句内容词)"].set_index("pos_class")["count"].to_dict()
    tests: List[Dict[str, Any]] = []
    for cls in CLASS_ORDER[:-1]:
        a, b = int(ev_cnt.get(cls, 0)), sum(ev_cnt.values()) - int(ev_cnt.get(cls, 0))
        c, d = int(bg_cnt.get(cls, 0)), sum(bg_cnt.values()) - int(bg_cnt.get(cls, 0))
        p = fisher_two_sided(a, b, c, d)
        tests.append({
            "pos_class": cls,
            "evidence_share": round(a / max(a + b, 1), 4),
            "background_share": round(c / max(c + d, 1), 4),
            "enrichment": round((a / max(a + b, 1)) / max(c / max(c + d, 1), 1e-9), 3),
            "fisher_p": round(p, 5),
        })

    summary = {
        "n_samples": int(len(df)),
        "n_evidence_words": len(evidence_all),
        "n_evidence_content": len(evidence_content),
        "n_background_content": len(background_content),
        "n_sentiment_hits": len(sentiment_hits),
        "sentiment_hit_words": sorted(set(sentiment_hits)),
        "enrichment_tests": tests,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("词性构成：\n%s", stat.to_string(index=False))
    logger.info("富集检验：\n%s", pd.DataFrame(tests).to_string(index=False))

    # ---- 图：证据内容词 vs 背景实词 的词性构成（分组柱状）
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=ST.strip(1, aspect=1.2))
    scope_rows = stat[stat.scope.isin(["证据词(内容词)", "背景(全句内容词)"])]
    x = np.arange(len(CLASS_ORDER))
    width = 0.36
    colors = {"证据词(内容词)": ST.COLOR["text"], "背景(全句内容词)": ST.COLOR["neutral"]}
    names = {"证据词(内容词)": "证据词（top-5 内容词）", "背景(全句内容词)": "全句实词（背景）"}
    for k, scope in enumerate(["证据词(内容词)", "背景(全句内容词)"]):
        sub = scope_rows[scope_rows.scope == scope].set_index("pos_class")["share"]
        vals = [float(sub.get(c, 0.0)) for c in CLASS_ORDER]
        ax.bar(x + (k - 0.5) * width, vals, width, color=colors[scope],
               edgecolor=ST.FRAME_COLOR, linewidth=0.5, label=names[scope])
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * width, v + 0.008, f"{v:.0%}", ha="center", va="bottom",
                    fontsize=ST.NOTE_FONT_SIZE)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_ORDER)
    ax.set_ylabel("词性占比")
    ax.set_ylim(0, max(0.72, float(scope_rows["share"].max()) + 0.1))
    ST.panel_label(ax, "(a) 证据词 vs 全句实词的词性构成")
    ST.style_axes(ax)
    fig.tight_layout()
    ST.legend_below(fig, *ax.get_legend_handles_labels(), ncol=2)
    ST.save_png(fig, OUT_FIG)
    logger.info("汇总 → %s", OUT_JSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
