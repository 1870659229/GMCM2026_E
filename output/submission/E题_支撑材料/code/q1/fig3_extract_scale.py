# -*- coding: utf-8 -*-
"""
论文 图3 —— 各模态原始序列规模与视觉检测质量（N = 100）

数据来源（均为 q1_handoff 交付包的实测产物，无需重跑特征提取管线）：
    q1_summary_wide.csv   -> 语音LLD帧数 / 视觉帧数 / 视觉逐位置检测率均值 / 人脸检测成功率

三联图：
    (a) 语音 LLD 序列长度分布（@100 Hz，218~2906 帧）
    (b) 视觉序列长度分布（67~875 帧，随原始帧率而异）
    (c) 逐位置人脸检测率均值分布（标注 4 条检测率=0 与 21 条检测率<1）

用法：
    python fig3_extract_scale.py
    python fig3_extract_scale.py --handoff <q1_handoff目录> --out <输出目录>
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


def resolve_handoff(explicit: str | None) -> Path:
    """按候选顺序定位 q1_handoff 目录（含 manifest.csv 者）。"""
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


def make_figure(wide: pd.DataFrame, out_png: Path) -> None:
    lld = wide["语音LLD帧数"]
    vis = wide["视觉帧数"]
    det = wide["视觉逐位置检测率均值"]
    n_zero = int((wide["人脸检测成功率"] < 1e-6).sum())
    n_partial = int((det < 0.999).sum())

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))

    ax = axes[0]
    ax.hist(lld, bins=20, color="#4C72B0", edgecolor="white")
    ax.set_xlabel("语音 LLD 帧数 @100 Hz")
    ax.set_ylabel("样本数")
    ax.set_title("(a) 语音 LLD 序列长度", fontsize=11)
    ax.text(0.98, 0.92, f"{lld.min()} ~ {lld.max()}　中位 {lld.median():.0f}",
            transform=ax.transAxes, ha="right", fontsize=9)

    ax = axes[1]
    ax.hist(vis, bins=20, color="#55A868", edgecolor="white")
    ax.set_xlabel("视觉有效帧数")
    ax.set_ylabel("样本数")
    ax.set_title("(b) 视觉序列长度", fontsize=11)
    ax.text(0.98, 0.92, f"{vis.min()} ~ {vis.max()}　中位 {vis.median():.0f}",
            transform=ax.transAxes, ha="right", fontsize=9)

    ax = axes[2]
    ax.hist(det, bins=20, color="#C44E52", edgecolor="white")
    ax.set_xlabel("逐位置人脸检测率均值")
    ax.set_ylabel("样本数")
    ax.set_title("(c) 人脸检测率分布", fontsize=11)
    ax.text(0.03, 0.92, f"检测率 = 0：{n_zero} 条（画面中无人脸）\n检测率 < 1：{n_partial} 条",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color="#333333",
            bbox=dict(facecolor="white", edgecolor="#CCCCCC", linewidth=0.5,
                      boxstyle="round,pad=0.35", alpha=0.9))

    fig.suptitle(f"图3  各模态原始序列规模与视觉检测质量（N = {len(wide)}）", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def report(wide: pd.DataFrame) -> None:
    """打印图中所依据的关键统计量，便于与论文正文数字逐项核对。"""
    lld, vis, det = wide["语音LLD帧数"], wide["视觉帧数"], wide["视觉逐位置检测率均值"]
    zero_ids = wide.loc[wide["人脸检测成功率"] < 1e-6, "样本编号"].tolist()
    sub = wide[det < 0.999]
    print("\n[图3 关键统计量]")
    print(f"  语音 LLD 帧数 min/中位/max = {lld.min()} / {lld.median():.0f} / {lld.max()}")
    print(f"  视觉帧数     min/中位/max = {vis.min()} / {vis.median():.0f} / {vis.max()}")
    print(f"  视觉帧数合计              = {int(vis.sum())}")
    print(f"  检测率均值   均值/中位    = {det.mean():.3f} / {det.median():.3f}")
    print(f"  检测率 < 1 的样本数       = {len(sub)}（区间 {sub['视觉逐位置检测率均值'].min():.3f}"
          f" ~ {sub['视觉逐位置检测率均值'].max():.3f}，中位 "
          f"{sub['视觉逐位置检测率均值'].median():.3f}）")
    print(f"  检测率 = 0 的样本数       = {len(zero_ids)}")
    for sid in zero_ids:
        print(f"      - {sid}")
    print(f"  三模态有效位置数恒为 50   = "
          f"{bool((wide[['文本有效位置数', '语音有效位置数', '视觉有效位置数']] == 50).all().all())}")
    print(f"  统一有效长度 L 恒为 50    = {bool((wide['统一有效长度L'] == 50).all())}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成论文图3：序列规模与检测率")
    ap.add_argument("--handoff", default=None, help="q1_handoff 目录（含 manifest.csv）")
    ap.add_argument("--out", default=None, help="输出目录，默认与脚本同目录")
    ap.add_argument("--name", default="图3_序列规模与检测率.png", help="输出文件名")
    args = ap.parse_args()

    font = setup_font()
    handoff = resolve_handoff(args.handoff)
    # 修复：图默认输出到 handoff/figures（论文素材统一目录），而非脚本所在 code/ 目录
    out_dir = Path(args.out) if args.out else handoff / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    wide = pd.read_csv(handoff / "q1_summary_wide.csv")

    print(f"[字体] {font}")
    print(f"[数据] {handoff}")
    report(wide)

    out_png = out_dir / args.name
    make_figure(wide, out_png)
    print(f"[输出] {out_png}  ({out_png.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
