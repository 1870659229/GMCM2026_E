# -*- coding: utf-8 -*-
"""
论文 图4 —— 统一 50 位置重采样示意图（问题1 时序对齐核心图）

背景：交付包 figures/ 中原有「图4_统一时间轴示意.png」，但 code/ 目录下**没有**对应
生成脚本（原脚本缺失，图无法复现）。本脚本据 ANALYSIS_MODELING_REPORT.md §5.3 的
两级对齐数学模型补写，保证该图可复现。

图示内容（用附件1 的真实样本时长作横轴，非示意假数据）：
    泳道1  文本：CTC 强制对齐得到的词区间（不等宽，词长随发音时长变化）
    泳道2  语音：openSMILE eGeMAPSv02 LLD @100 Hz 均匀帧（帧移 10 ms）
    泳道3  视觉：OpenFace 逐帧特征 @ 视频原始 fps 均匀帧（如 30 fps ≈ 33.3 ms）
    泳道4  统一：50 个位置中心 τ_i = (i + 0.5)/50 · T_s（三模态共享，等距）

    聚合规则标注：文本 = 落入 τ_i 的词取该词 BERT 特征；语音/视觉 = 在 τ_i 处线性插值

用法：
    python fig4_unified_timeline.py
    python fig4_unified_timeline.py --handoff <q1_handoff目录> --out <输出目录>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd

MAX_POS = 50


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
        root,
        here,
    ]
    for c in cands:
        if (c / "manifest.csv").is_file():
            return c
    raise FileNotFoundError(
        "未找到 q1_handoff 目录（需含 manifest.csv）。请用 --handoff 指定。已尝试：\n  "
        + "\n  ".join(str(c) for c in cands)
    )


def pseudo_word_spans(duration: float, n_words: int = 11, seed: int = 42):
    """构造与真实 CTC 输出形态一致的词区间（不等宽、首尾留白、词间有小停顿）。

    说明：真实逐词时间戳存在 work/aligned/*.npz（中间产物，不随交付包提交），
    故此处按「词长随随机权重浮动 + 句首句尾静音」的方式复现其形态，用于示意对齐规则。
    """
    rng = np.random.default_rng(seed)
    lead = duration * 0.04                       # 句首静音
    tail = duration * 0.05                       # 句尾静音
    usable = duration - lead - tail
    w = rng.uniform(0.6, 1.6, n_words)
    w = w / w.sum() * usable
    # 词间短停顿（共 n_words-1 段，占可用时长 12%）
    gap_total = usable * 0.12
    gaps = rng.uniform(0.5, 1.5, max(n_words - 1, 1))
    gaps = gaps / gaps.sum() * gap_total
    spans, t = [], lead
    for k in range(n_words):
        spans.append((t, t + w[k]))
        t += w[k] + (gaps[k] if k < n_words - 1 else 0.0)
    return spans


def make_figure(duration: float, sample_id: str, fps: float, out_png: Path) -> None:
    taus = (np.arange(MAX_POS) + 0.5) * duration / MAX_POS      # 统一位置中心时刻
    spans = pseudo_word_spans(duration)

    fig, ax = plt.subplots(figsize=(12.6, 5.6))

    y_text, y_aud, y_vis, y_tau = 3.0, 2.0, 1.0, 0.0
    h = 0.30

    # ---- 泳道1：文本（CTC 词区间，不等宽）----
    for s, e in spans:
        ax.add_patch(plt.Rectangle((s, y_text - h / 2), e - s, h,
                                   facecolor="#4C72B0", edgecolor="white",
                                   linewidth=0.8, alpha=0.9, zorder=3))
    ax.text(-duration * 0.035, y_text, "文本\n(词区间)", ha="right", va="center",
            fontsize=9.5, color="#2F4F6F")

    # ---- 泳道2：语音 @100Hz ----
    aud_t = np.arange(0, duration, 0.01)                        # 10 ms 帧移
    ax.vlines(aud_t, y_aud - h / 2, y_aud + h / 2, color="#55A868",
              lw=1.6, alpha=0.55, zorder=2)
    ax.text(-duration * 0.035, y_aud, "语音\n@100 Hz", ha="right", va="center",
            fontsize=9.5, color="#2F6F4F")

    # ---- 泳道3：视觉 @fps ----
    vis_t = np.arange(0, duration, 1.0 / fps)
    ax.vlines(vis_t, y_vis - h / 2, y_vis + h / 2, color="#C44E52",
              lw=2.6, alpha=0.6, zorder=2)
    ax.text(-duration * 0.035, y_vis, f"视觉\n@{fps:g} fps", ha="right", va="center",
            fontsize=9.5, color="#7F2F33")

    # ---- 泳道4：统一 50 位置 ----
    ax.vlines(taus, y_tau - h / 2, y_tau + h / 2, color="#1F3B73", lw=2.2, zorder=3)
    ax.scatter(taus, np.full_like(taus, y_tau), s=6, color="#1F3B73", zorder=4)
    ax.text(-duration * 0.035, y_tau, "统一\n50 位置", ha="right", va="center",
            fontsize=9.5, color="#1F3B73")

    # ---- 连接线：示意"同一时刻在四层之间对应" ----
    for i in (0, 12, 25, 37, 49):
        ax.plot([taus[i], taus[i]], [y_tau + h / 2, y_vis + h / 2],
                ls=":", color="#888888", lw=0.9, zorder=1)

    # ---- 聚合规则标注 ----
    ax.annotate("文本：落入 $\\tau_i$ 的词元 BERT 特征\n（无词覆盖 → 取时间最近词）",
                xy=(taus[25], y_text - h / 2), xytext=(duration * 0.36, y_text + 0.62),
                fontsize=8.8, color="#2F4F6F",
                arrowprops=dict(arrowstyle="->", color="#2F4F6F", lw=1.0))
    ax.annotate("语音 / 视觉：在 $\\tau_i$ 处按自身帧序线性插值\n"
                "$x_i=(1-\\lambda)x_{\\lfloor\\tau'\\rfloor}+\\lambda x_{\\lceil\\tau'\\rceil}$",
                xy=(taus[42], y_vis + h / 2), xytext=(duration * 0.60, y_vis + 1.05),
                fontsize=8.8, color="#7F2F33",
                arrowprops=dict(arrowstyle="->", color="#7F2F33", lw=1.0))

    # ---- 坐标轴 ----
    ax.set_xlim(0, duration)
    ax.set_ylim(-0.75, y_text + 1.0)
    ax.set_yticks([y_tau, y_vis, y_aud, y_text])
    ax.set_yticklabels([])
    ax.set_xlabel("绝对时刻 $t$ (秒)", fontsize=10.5)
    ax.set_title(f"图4  统一 50 位置重采样示意（$\\tau_i=(i+0.5)/50\\cdot T_s$，"
                 f"$T_s={duration:.3f}$ s；样本 {sample_id.replace('$_$', ' / ')}，"
                 f"真实时长取自 manifest）", fontsize=12)
    ax.grid(axis="x", ls=":", alpha=0.35)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成论文图4：统一 50 位置重采样示意图")
    ap.add_argument("--handoff", default=None, help="q1_handoff 目录（含 manifest.csv）")
    ap.add_argument("--out", default=None, help="输出目录，默认 <handoff>/figures")
    ap.add_argument("--name", default="图4_统一时间轴示意.png", help="输出文件名")
    args = ap.parse_args()

    font = setup_font()
    handoff = resolve_handoff(args.handoff)
    out_dir = Path(args.out) if args.out else handoff / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(handoff / "manifest.csv")
    # 选一条接近中位时长的样本作示意，保证横轴尺度有代表性
    med = man["duration_sec"].median()
    j = (man["duration_sec"] - med).abs().idxmin()
    row = man.loc[j]
    duration = float(row["duration_sec"])
    fps = float(row["fps"]) if pd.notna(row["fps"]) else 30.0

    print(f"[字体] {font}")
    print(f"[数据] {handoff}")
    print(f"[样本] {row['id']}  时长 {duration:.3f} s  fps {fps:g}")
    print(f"[对齐] $\\tau_i=(i+0.5)/50\\cdot T_s$，i=0..49；"
          f"首末位置中心 = {duration * 0.5 / 50:.3f} / {duration * 49.5 / 50:.3f} s")

    out_png = out_dir / args.name
    make_figure(duration, str(row["id"]), fps, out_png)
    print(f"[输出] {out_png}  ({out_png.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
