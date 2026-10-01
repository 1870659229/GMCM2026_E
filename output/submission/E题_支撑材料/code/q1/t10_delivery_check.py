"""Q1-T10 交付自检：按赛题第四节要求逐项核对产物齐备性与提交合规性。

用法：python t10_delivery_check.py
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

MAX_ATTACH_MB = 50.0
SUMMARY_ROWS_EXPECTED = 300          # 100 样本 × 3 模态（长表）
SUMMARY_KEYWORDS = ("样本", "模态", "时长", "维度", "粒度")
TEXT_SUFFIXES = (".md", ".csv", ".py", ".txt")
IDENTITY_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("邮箱", r"[\w.+-]+@[\w-]+\.[\w.]{2,}"),
    ("队伍编号/队号", r"(队伍编号|队号|参赛队号|team\s*id|队伍号)"),
    ("学号/队员", r"(学号|队员|参赛队员|指导教师|通讯作者)"),
    ("院校", r"(大学|学院|school|university)"),
)
TEXT_SUFFIX_EXTS = tuple(TEXT_SUFFIXES)
RESULT_ICON = {True: "PASS", False: "FAIL"}


def check_features() -> List[Tuple[str, bool, str]]:
    """题面(一)2：全量原始特征文件随附件提交。"""
    out: List[Tuple[str, bool, str]] = []
    pkl = C.FEAT_DIR / "q1_features.pkl"
    npz = C.FEAT_DIR / "q1_features.npz"
    out.append(("特征文件 .pkl 存在", pkl.is_file(), f"{pkl.name} {pkl.stat().st_size / 1e6:.1f} MB"
                if pkl.is_file() else "缺失"))
    out.append(("特征文件 .npz 存在", npz.is_file(), f"{npz.name} {npz.stat().st_size / 1e6:.1f} MB"
                if npz.is_file() else "缺失"))
    if pkl.is_file():
        with pkl.open("rb") as fh:
            f = pickle.load(fh)
        n = len(f["id"])
        shapes = {m: f[m].shape for m in ("text", "audio", "vision")}
        nan = sum(int(np.isnan(f[m]).sum()) for m in ("text", "audio", "vision"))
        out.append(("样本数 = 100", n == 100, f"n={n}"))
        out.append(("三模态形状 (100,50,D)", all(s[0] == 100 and s[1] == 50 for s in shapes.values()),
                    str(shapes)))
        out.append(("无 NaN/Inf", nan == 0, f"NaN={nan}"))
        out.append(("标签字段齐备", "regression_labels" in f and "classification_labels" in f,
                    "regression_labels + classification_labels"))
    return out


def check_summary() -> List[Tuple[str, bool, str]]:
    """题面(一)2：全量结果汇总表（含样本编号/模态类型/原始有效时长/特征维度/对齐粒度）。"""
    out: List[Tuple[str, bool, str]] = []
    p = C.OUT_DIR / "q1_summary_100.csv"
    if not p.is_file():
        return [("汇总表存在", False, "缺失")]
    df = pd.read_csv(p)
    out.append(("汇总表行数 = 300", len(df) == SUMMARY_ROWS_EXPECTED, f"{len(df)} 行"))
    header = "".join(map(str, df.columns))
    missing = [k for k in SUMMARY_KEYWORDS if k not in header]
    out.append(("汇总表含 5 类关键列", not missing, f"缺: {missing}" if missing else
                f"列={list(df.columns)}"))
    return out


def check_artifacts() -> List[Tuple[str, bool, str]]:
    """题面(一)3/(一)4：典型样本验证 + 可复现性说明。"""
    figs = sorted(C.FIG_DIR.glob("alignment_*.png"))
    readme = C.OUT_DIR / "README_reproduce.md"
    return [
        ("典型样本对齐图 ≥1", len(figs) >= 1, f"{len(figs)} 张: {[f.name for f in figs][:2]}"),
        ("可复现性说明存在", readme.is_file(), readme.name if readme.is_file() else "缺失"),
        ("同源/归属核验表", (C.TABLE_DIR / "t9_a2_membership.csv").is_file()
         and (C.TABLE_DIR / "cross_validation.csv").is_file(), "t9_a2_membership + cross_validation"),
    ]


def check_paper() -> List[Tuple[str, bool, str]]:
    """题面(一)：论文正文须按竞赛统一格式撰写，不得仅存于附件。

    注意：E题/ 下的 docx 是赛题原文的 Word 版，非本队论文，需排除。
    """
    exclude = ("node_modules", "tools", "E题", "\\.git")
    found = []
    for pat in ("*.docx", "*.tex", "*.pdf"):
        for p in Path(C.ROOT).rglob(pat):
            sp = str(p)
            if any(e in sp for e in exclude):
                continue
            found.append(p)
    names = [p.name for p in found]
    has_paper = any(("论文" in n) or ("paper" in n.lower()) for n in names)
    detail = f"候选 {len(names)} 个: {names[:5]}" if names else "未找到任何论文文件"
    return [("论文正文文件（docx/tex/pdf）", has_paper, detail)]


def collect_submission() -> List[Path]:
    """待提交文本/二进制文件清单（按 README §9 的提交包构成）。"""
    items: List[Path] = []
    for pat in ("*.csv", "*.md"):
        items.extend(sorted(C.OUT_DIR.glob(pat)))
    for sub in ("tables", "features", "figures"):
        d = C.OUT_DIR / sub
        if d.is_dir():
            items.extend(sorted(p for p in d.iterdir() if p.is_file()))
    items.extend(sorted(p for p in Path(__file__).resolve().parent.glob("*.py")))
    return [p for p in items if p.is_file() and not p.name.endswith(".bak")]


def check_size_and_identity(items: List[Path]) -> List[Tuple[str, bool, str]]:
    """题面(二)：总附件 ≤50MB；严禁出现队伍/单位/姓名信息。"""
    total = sum(p.stat().st_size for p in items)
    out: List[Tuple[str, bool, str]] = [
        (f"提交包体积 ≤ {MAX_ATTACH_MB:.0f} MB", total / 1048576 <= MAX_ATTACH_MB,
         f"{total / 1048576:.2f} MB（{len(items)} 个文件）"),
    ]
    hits: List[str] = []
    for p in items:
        if p.suffix.lower() not in TEXT_SUFFIX_EXTS:
            continue
        if p.name == Path(__file__).name:
            continue                      # 跳过自检脚本自身（内含检测模式字符串，会自指）
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            hits.append(f"{p.name}: 读取失败 {exc}")
            continue
        if p.suffix.lower() == ".csv":
            text = text.split("\n", 1)[0]  # 仅扫表头：逐样本表含原始转写台词，非身份信息
        for label, pat in IDENTITY_PATTERNS:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                line_no = text[:m.start()].count("\n") + 1
                hits.append(f"{p.name}:{line_no} [{label}] {m.group(0)}")
    out.append(("无身份信息泄露（人工复核命中项）", len(hits) == 0,
                "无命中" if not hits else f"{len(hits)} 处命中:\n      " + "\n      ".join(hits[:8])))
    return out


def main() -> int:
    print("=" * 76)
    print("Q1 交付自检（对照赛题第四节：论文正文要求 + 附件提交要求）")
    print("=" * 76)

    groups = [
        ("(一)2 全量特征文件", check_features()),
        ("(一)2 全量结果汇总表", check_summary()),
        ("(一)3/(一)4 典型样本与可复现性", check_artifacts()),
        ("(一) 论文正文", check_paper()),
    ]
    items = collect_submission()
    groups.append(("(二) 附件合规性", check_size_and_identity(items)))

    n_pass = n_all = 0
    for title, rows in groups:
        print(f"\n【{title}】")
        for name, ok, detail in rows:
            n_all += 1
            n_pass += int(ok)
            print(f"  [{RESULT_ICON[ok]}] {name:<28s} {detail}")
    print("\n" + "=" * 76)
    print(f"自检结果：{n_pass}/{n_all} 项通过")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
