# -*- coding: utf-8 -*-
"""
论文 图2 —— 附件1 原始样本实测数据探查（N = 100）

数据来源（均为 q1_handoff 交付包的实测产物，无需重跑特征提取管线）：
    manifest.csv          -> 时长 duration_sec / 帧率 fps / 分辨率 width,height / 文件大小 size_mb
    q1_summary_wide.csv   -> 情感极性 情感极性 / 统一时间轴长度 统一时间轴长度_秒

四联图：
    (a) 视频时长分布（直方图 + 中位数线）
    (b) 视频帧率分布（柱状图）
    (c) 分辨率分布（横向柱状图，共 8 种）
    (d) 情感极性标注分布（Positive / Neutral / Negative）

用法：
    python fig2_data_probe.py
    python fig2_data_probe.py --handoff <q1_handoff目录> --out <输出目录>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd


# ---------------------------------------------------------------- 字体与样式
def setup_font() -> str:
    """自动挑选可用的中文字体；找不到时给出明确告警（避免图中出现方块）。"""
    avail = {f.name for f in fm.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun", "KaiTi"):
        if name in avail:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    print("[警告] 未找到中文字体，图中中文可能显示为方块；请安装 Microsoft YaHei 或 SimHei。")
    return "DejaVu Sans"


# ---------------------------------------------------------------- 数据定位
def resolve_handoff(explicit: str | None) -> Path:
    """按候选顺序定位 q1_handoff 目录（含 manifest.csv 者）。

    修复：原候选列表遗漏了 `root` 自身（脚本位于 `<handoff>/code/`，其 parent
    即 handoff 根目录），导致在未显式传 --handoff 时必然抛出 FileNotFoundError。
    """
    cands = []
    if explicit:
        cands.append(Path(explicit))
    here = Path(__file__).resolve().parent
    root = here.parent
    cands += [
        root / "_q1_extract" / "q1_handoff",
        root / "q1_handoff",
        root,                                    # 修复：handoff 包自身
        root / "2026" / "E题_20260923082917" / "q1_handoff" / "q1_handoff",
        here,
    ]
    for c in cands:
        if (c / "manifest.csv").is_file():
            return c
    raise FileNotFoundError(
        "未找到 q1_handoff 目录（需含 manifest.csv）。请用 --handoff 指定，"
        "或先从 q1_handoff.zip 解压到工作区。已尝试：\n  " + "\n  ".join(str(c) for c in cands)
    )


# ---------------------------------------------------------------- 绘图
def make_figure(man: pd.DataFrame, wide: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))

    # (a) 时长分布
    ax = axes[0, 0]
    d = man["duration_sec"]
    ax.hist(d, bins=20, color="#4C72B0", edgecolor="white")
    ax.axvline(d.median(), color="#C44E52", ls="--", lw=1.4,
               label=f"中位数 {d.median():.3f} s")
    ax.set_xlabel("视频时长 (s)")
    ax.set_ylabel("样本数")
    ax.set_title("(a) 附件1 样本时长分布", fontsize=11)
    ax.legend(fontsize=9)

    # (b) 帧率分布
    ax = axes[0, 1]
    fps_vc = man["fps"].value_counts().sort_index()
    ax.bar([f"{v:g}" for v in fps_vc.index], fps_vc.values, color="#55A868", edgecolor="white")
    ax.set_xlabel("帧率 (fps)")
    ax.set_ylabel("样本数")
    ax.set_title("(b) 视频帧率分布", fontsize=11)
    for i, v in enumerate(fps_vc.values):
        ax.text(i, v + 1.2, str(v), ha="center", fontsize=9)

    # (c) 分辨率分布
    ax = axes[1, 0]
    res = man.groupby(["width", "height"]).size().sort_values(ascending=False)
    labels = [f"{w}×{h}" for w, h in res.index]
    ax.barh(labels[::-1], res.values[::-1], color="#C44E52", edgecolor="white")
    ax.set_xlabel("样本数")
    ax.set_title(f"(c) 分辨率分布（共 {len(res)} 种）", fontsize=11)
    for i, v in enumerate(res.values[::-1]):
        ax.text(v + 0.6, i, str(v), va="center", fontsize=9)

    # (d) 情感极性分布
    ax = axes[1, 1]
    pol = wide["情感极性"].value_counts()
    colors = {"Positive": "#C44E52", "Neutral": "#8C8C8C", "Negative": "#4C72B0"}
    ax.bar(pol.index, pol.values, color=[colors.get(k, "#999999") for k in pol.index],
           edgecolor="white")
    ax.set_ylabel("样本数")
    ax.set_title("(d) 情感极性标注分布", fontsize=11)
    for i, v in enumerate(pol.values):
        ax.text(i, v + 0.8, str(v), ha="center", fontsize=9.5)

    fig.suptitle(f"图2  附件1 原始样本实测数据探查（N = {len(man)}）", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def report(man: pd.DataFrame, wide: pd.DataFrame) -> None:
    """打印图中所依据的关键统计量，便于与论文正文数字逐项核对。"""
    d = man["duration_sec"]
    print("\n[图2 关键统计量]")
    print(f"  样本数 N               = {len(man)}")
    print(f"  video_id 数            = {man['video_id'].nunique()}")
    print(f"  时长 min/中位/max (s)  = {d.min():.3f} / {d.median():.3f} / {d.max():.3f}")
    print(f"  时长 均值/标准差 (s)   = {d.mean():.3f} / {d.std():.3f}")
    print(f"  帧率种类               = {[f'{v:g}' for v in sorted(man['fps'].dropna().unique())]}")
    print(f"  帧率计数               = {man['fps'].value_counts().sort_index().to_dict()}")
    print(f"  分辨率种类             = {len(man.groupby(['width', 'height']))} 种")
    print(f"  文件大小 min/中位/max  = {man['size_mb'].min():.2f} / "
          f"{man['size_mb'].median():.2f} / {man['size_mb'].max():.2f} MB")
    print(f"  极性分布               = {wide['情感极性'].value_counts().to_dict()}")
    print(f"  情感强度 label 范围    = [{wide['情感强度标签'].min():.4f}, "
          f"{wide['情感强度标签'].max():.4f}]")
    print(f"  全部样本含音轨         = {bool(man['has_audio'].all())}")
    print("  提示：题面标称时长区间为 2.648~34.567 s，与实测不一致，论文以实测为准。\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成论文图2：附件1 数据探查")
    ap.add_argument("--handoff", default=None, help="q1_handoff 目录（含 manifest.csv）")
    ap.add_argument("--out", default=None, help="输出目录，默认 <handoff>/figures")
    ap.add_argument("--name", default="图2_附件1数据探查.png", help="输出文件名")
    args = ap.parse_args()

    font = setup_font()
    handoff = resolve_handoff(args.handoff)
    # 修复：图默认输出到 handoff/figures（论文素材统一目录），而非脚本所在 code/ 目录
    out_dir = Path(args.out) if args.out else handoff / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(handoff / "manifest.csv")
    wide = pd.read_csv(handoff / "q1_summary_wide.csv")

    print(f"[字体] {font}")
    print(f"[数据] {handoff}")
    report(man, wide)

    out_png = out_dir / args.name
    make_figure(man, wide, out_png)
    print(f"[输出] {out_png}  ({out_png.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
