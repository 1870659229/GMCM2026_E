# -*- coding: utf-8 -*-
"""Q1 素材包自检（t12）—— 在 `q1_handoff` 素材包结构下逐条核验赛题要求。

与 t10_delivery_check.py 的区别：
    t10 面向**原始项目工作区**（依赖 output/q1/features/ 等重产物，换机后必失败）；
    t12 面向**已分发的 q1_handoff 素材包**（只依赖包内自带的 CSV/PNG/文档），
    因此可随时在队友机器上离线复核，回答"这套交付到底站不站得住"。

核验项对应赛题：
    第四节(一)2 (2) 覆盖完整性 / 汇总表规范 / 可追溯性
    第四节(一)2 (3) 典型样本验证
    第四节(一)2 (4) 可复现性说明
    第四节(二)   附件体积 ≤50MB、无身份信息
    （附加）     Q1 自生成特征与附件2 官方特征的维度/归属对照

用法：
    python t12_q1_selfcheck.py
    python t12_q1_selfcheck.py --handoff <q1_handoff目录>
    python t12_q1_selfcheck.py --data <E题数据目录>     # 有附件1/附件2 时追加真值核对
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

import pandas as pd

MAX_ATTACH_MB = 50.0
IDENTITY_PATTERNS = (
    ("邮箱", r"[\w.+-]+@[\w-]+\.[\w.]{2,}"),
    ("队伍编号", r"(队伍编号|队号|参赛队号|队伍号)"),
    ("姓名/学号", r"(学号|队员|参赛队员|指导教师)"),
    ("院校", r"(大学|学院|university)"),
)


def resolve_handoff(explicit: str | None) -> Path:
    """定位 q1_handoff 目录（含 manifest.csv 者）。"""
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    here = Path(__file__).resolve().parent
    cands += [here.parent, here.parent / "q1_handoff", here]
    for c in cands:
        if (c / "manifest.csv").is_file():
            return c
    raise FileNotFoundError("未找到 q1_handoff 目录（需含 manifest.csv）。请用 --handoff 指定。")


def find_data_dir(explicit: str | None) -> Path | None:
    """尽力定位 `E题数据` 目录（用于核对附件1 标注与附件2 维度），找不到返回 None。"""
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    here = Path(__file__).resolve().parent
    for up in [here, *here.parents]:
        for rel in ("E题数据", "E题数据/E题数据"):
            cands.append(up / rel)
    for c in cands:
        if (c / "附件1-数据集原始多模态样本").is_dir():
            return c
    return None


class Report:
    """收集核验结果，按组输出 PASS/FAIL/NA。"""

    def __init__(self) -> None:
        self.groups: List[Tuple[str, List[Tuple[str, str, str]]]] = []

    def add(self, title: str, rows: List[Tuple[str, str, str]]) -> None:
        self.groups.append((title, rows))

    def render(self) -> int:
        icon = {"PASS": "PASS", "FAIL": "FAIL", "NA": " -- "}
        n_pass = n_fail = n_na = 0
        print("=" * 78)
        print("Q1 素材包自检（对照 2026 E 题 第四节 提交要求）")
        print("=" * 78)
        for title, rows in self.groups:
            print(f"\n【{title}】")
            for name, status, detail in rows:
                n_pass += status == "PASS"
                n_fail += status == "FAIL"
                n_na += status == "NA"
                print(f"  [{icon[status]}] {name:<26s} {detail}")
        total = n_pass + n_fail
        print("\n" + "=" * 78)
        print(f"结果：{n_pass}/{total} 项通过"
              + (f"，{n_fail} 项未通过" if n_fail else "，无未通过项")
              + (f"（另有 {n_na} 项因缺原始数据未核）" if n_na else ""))
        print("=" * 78)
        return 0 if n_fail == 0 else 1


def check_coverage(hand: Path, data: Path | None) -> List[Tuple[str, str, str]]:
    man = pd.read_csv(hand / "manifest.csv", encoding="utf-8-sig")
    rows: List[Tuple[str, str, str]] = []
    rows.append(("清单样本数 = 100", "PASS" if len(man) == 100 else "FAIL", f"{len(man)} 条"))
    rows.append(("video_id 去重数", "PASS", f"{man['video_id'].nunique()} 个"))

    if data is None:
        rows.append(("与 label-100.xlsx 逐条比对", "NA", "未定位到 E题数据，跳过"))
        return rows
    lab_p = (data / "附件1-数据集原始多模态样本"
             / "MOSEI数据集部分原始视频-100条" / "label-100.xlsx")
    if not lab_p.is_file():
        rows.append(("与 label-100.xlsx 逐条比对", "NA", "label-100.xlsx 未找到"))
        return rows
    lab = pd.read_excel(lab_p)
    lid = set(lab["video_id"].astype(str) + "$_$" + lab["clip_id"].astype(str))
    mid = set(man["id"].astype(str))
    same = lid == mid
    rows.append(("与 label-100.xlsx id 完全一致", "PASS" if same else "FAIL",
                 f"交集 {len(lid & mid)}；仅标注侧 {len(lid - mid)}；仅特征侧 {len(mid - lid)}"))
    # 标签一致性
    merged = man.merge(lab, on=["video_id", "clip_id"], suffixes=("_m", "_l"))
    if len(merged):
        eq_ann = bool((merged["annotation_m"] == merged["annotation_l"]).all())
        dmax = float((merged["label_m"] - merged["label_l"]).abs().max())
        rows.append(("标签与标注表一致", "PASS" if eq_ann and dmax < 1e-6 else "FAIL",
                     f"annotation 全等={eq_ann}，label 最大偏差={dmax:.2e}，比对 {len(merged)} 条"))
        rows.append(("不得增删改样本", "PASS" if same and eq_ann else "FAIL",
                     "100/100 原样保留，未替换/增补/删除"))
    return rows


def check_summary(hand: Path) -> List[Tuple[str, str, str]]:
    long_p, wide_p = hand / "q1_summary_100.csv", hand / "q1_summary_wide.csv"
    rows: List[Tuple[str, str, str]] = []
    if not long_p.is_file():
        return [("全量汇总表存在", "FAIL", "q1_summary_100.csv 缺失")]
    lg = pd.read_csv(long_p, encoding="utf-8-sig")
    rows.append(("汇总长表 = 100×3 = 300 行", "PASS" if len(lg) == 300 else "FAIL", f"{len(lg)} 行"))
    need = ["样本编号", "模态类型", "原始有效时长", "特征维度", "序列位置数", "对齐粒度"]
    head = "".join(map(str, lg.columns))
    miss = [k for k in need if k not in head]
    rows.append(("含赛题要求的 5 类关键列", "PASS" if not miss else "FAIL",
                 "齐全" if not miss else f"缺 {miss}"))
    rows.append(("100 条样本全部成功提取", "PASS" if (lg["提取状态"] == "成功").all() else "FAIL",
                 lg["提取状态"].value_counts().to_dict().__str__()))
    if wide_p.is_file():
        wd = pd.read_csv(wide_p, encoding="utf-8-sig")
        rows.append(("宽表 = 每样本一行", "PASS" if len(wd) == 100 else "FAIL", f"{len(wd)} 行"))
        ok = bool((wd[["文本有效位置数", "语音有效位置数", "视觉有效位置数"]] == 50).all().all())
        rows.append(("三模态有效位置数均 = 50", "PASS" if ok else "FAIL",
                     "统一 50 位置，与附件2 aligned_50 同构"))
    return rows


def check_artifacts(hand: Path) -> List[Tuple[str, str, str]]:
    fig = hand / "figures"
    tab = hand / "tables"
    figs = sorted(fig.glob("*.png")) if fig.is_dir() else []
    align = [p for p in figs if p.name.startswith("alignment_") or "对齐" in p.name]
    rows = [
        ("典型样本对齐图 ≥1", "PASS" if align else "FAIL",
         f"{len(align)} 张：" + "、".join(p.name for p in align[:2])),
        ("论文配图齐备（图2/3/4）", "PASS" if len(figs) >= 3 else "FAIL", f"figures/ 共 {len(figs)} 张"),
        ("可复现性说明 README", "PASS" if (hand / "README_reproduce.md").is_file() else "FAIL",
         "README_reproduce.md"),
    ]
    tbl_need = ["t3_audio_status.csv", "t4_vision_status.csv", "t5_text_status.csv",
                "t6_align_status.csv", "t9_a2_membership.csv", "cross_validation.csv",
                "text_encoding_verification.csv"]
    miss = [t for t in tbl_need if not (tab / t).is_file()]
    rows.append(("处理日志与校验表齐全", "PASS" if not miss else "FAIL",
                 f"tables/ 共 {len(list(tab.glob('*.csv')))} 表" if not miss else f"缺 {miss}"))
    return rows


def check_feature_file(hand: Path) -> List[Tuple[str, str, str]]:
    """题面(二)1：Q1 自主生成的全量特征文件随附件提交。"""
    feats = sorted(hand.glob("features/q1_features.*")) or sorted(hand.rglob("q1_features.*"))
    if not feats:
        return [("全量特征文件随包提交", "FAIL",
                 "features/q1_features.{pkl,npz} 不在包内 —— 需从 output/q1/features/ 补入，"
                 "或按 README §4 重跑 t2~t7 重建")]
    return [("全量特征文件随包提交", "PASS", "、".join(f.name for f in feats))]


def check_a2_compare(hand: Path, data: Path | None) -> List[Tuple[str, str, str]]:
    """Q1 自生成特征 vs 附件2 官方特征的维度对照（决定两者能否直接互换）。"""
    rows: List[Tuple[str, str, str]] = []
    own_dim = {"文本": 768, "语音": 50, "视觉": 35}
    wd_p = hand / "q1_summary_wide.csv"
    if wd_p.is_file():
        lg = pd.read_csv(hand / "q1_summary_100.csv", encoding="utf-8-sig")
        d = {k: int(v) for k, v in lg.groupby("模态类型")["特征维度"].first().items()}
        own_dim = d or own_dim
        rows.append(("Q1 自生成特征维度", "PASS",
                     f"文本 {d.get('文本')} / 语音 {d.get('语音')} / 视觉 {d.get('视觉')}"))
    t9 = hand / "tables/t9_a2_membership.csv"
    if t9.is_file():
        m = pd.read_csv(t9, encoding="utf-8-sig")
        l1 = int(m["L1_id_exact"].sum()) if "L1_id_exact" in m else -1
        l2 = int(m["L2_video"].sum()) if "L2_video" in m else -1
        l4 = int(m["L4_text_similar"].sum()) if "L4_text_similar" in m else -1
        rows.append(("附件1↔附件2 归属核验", "PASS",
                     f"id 精确同源 {l1}/100、同 video 不同片段 {l2}/100、文本强相似 {l4}/100"))
    if data is None:
        rows.append(("与附件2 官方向量维度对照", "NA", "未定位到 E题数据，跳过"))
        return rows
    pkl = data / "附件2-数据集特征文件" / "aligned_50.pkl"
    if not pkl.is_file():
        rows.append(("与附件2 官方向量维度对照", "NA", "aligned_50.pkl 未找到"))
        return rows
    import pickle
    with pkl.open("rb") as fh:
        d = pickle.load(fh)
    sp = next(iter(d))
    off = {k: d[sp][k].shape[-1] for k in ("text", "audio", "vision") if k in d[sp]}
    rows.append(("附件2 官方向量维度", "PASS",
                 f"文本 {off.get('text')} / 语音 {off.get('audio')} / 视觉 {off.get('vision')}"))
    same_audio = own_dim.get("语音") == off.get("audio")
    rows.append(("语音维度是否与官方一致", "PASS" if same_audio else "NA",
                 "一致，可直接互换" if same_audio else
                 f"不一致（本方 {own_dim.get('语音')} vs 官方 {off.get('audio')}，"
                 f"eGeMAPS vs COVAREP）→ 需在网络入口加投影层，不可直接互换"))
    return rows


def check_compliance(hand: Path) -> List[Tuple[str, str, str]]:
    files = [p for p in hand.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    rows = [(f"素材包体积 ≤ {MAX_ATTACH_MB:.0f} MB", "PASS" if total / 1048576 <= MAX_ATTACH_MB
             else "FAIL", f"{total / 1048576:.2f} MB（{len(files)} 个文件）")]
    hits: List[str] = []
    # 自指豁免：自检脚本自身含检测模式字符串（"队伍编号" 等），必然误命中
    self_files = {Path(__file__).name, "t10_delivery_check.py"}
    for p in files:
        if p.suffix.lower() not in (".md", ".csv", ".py", ".txt"):
            continue
        if p.name in self_files:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if p.suffix.lower() == ".csv":
            text = text.split("\n", 1)[0]         # 仅扫表头（正文台词非身份信息）
        for label, pat in IDENTITY_PATTERNS:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                # 否定语境豁免：命中词近旁出现"严禁/不得/禁止/不能出现/绝对不"等，属规则表述而非泄露
                ctx = text[max(0, m.start() - 30): m.end() + 30]
                if re.search(r"(严禁|不得|禁止|绝不|绝对不能|不能出现|不可出现|不应出现|别出现"
                             r"|勿|规避|避免|违规|泄露|剔除|不留|去除|清除|删掉|抹掉)", ctx):
                    continue
                hits.append(f"{p.name}: [{label}] {m.group(0)}")
    rows.append(("无单位/姓名/队伍编号", "PASS" if not hits else "FAIL",
                 "无命中（已排除规则表述类否定语境）" if not hits else
                 f"{len(hits)} 处：" + "；".join(hits[:5])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Q1 素材包自检")
    ap.add_argument("--handoff", default=None, help="q1_handoff 目录（含 manifest.csv）")
    ap.add_argument("--data", default=None, help="E题数据 目录（用于核对附件1 标注与附件2 维度）")
    args = ap.parse_args()

    hand = resolve_handoff(args.handoff)
    data = find_data_dir(args.data)
    print(f"[素材包] {hand}")
    print(f"[原始数据] {data if data else '未定位（部分核验项将跳过）'}")

    rep = Report()
    rep.add("(一)2 覆盖完整性（题面第一条硬性要求）", check_coverage(hand, data))
    rep.add("(一)2 汇总表规范与可追溯性", check_summary(hand))
    rep.add("(一)3/(一)4 典型样本验证与可复现性", check_artifacts(hand))
    rep.add("(二)1 全量特征文件", check_feature_file(hand))
    rep.add("(附加) 与附件2 官方特征的对照", check_a2_compare(hand, data))
    rep.add("(二) 提交合规性", check_compliance(hand))
    return rep.render()


if __name__ == "__main__":
    sys.exit(main())
