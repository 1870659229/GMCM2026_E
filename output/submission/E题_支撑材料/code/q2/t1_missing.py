"""Q2-T1 缺失检测器与人工缺失注入。

两层设计（与 §6.2 一致）：
  1) 建模层掩码："信号存在性"掩码 —— audio/vision 逐位置是否非全零行，text 取 attention_mask。
     理由：附件2 基线中 54.7%/57.2% 的全零行是静音/无脸的自然输出，模型需要的是
     "该位置有无信号"，天然静音与注入缺失在特征层同构，统一按 mask=0 处理即可鲁棒。
  2) 统计层检测：§6.2 三判据识别附件3 中"相对基线的异常零区段"，
     用于缺失规律统计表与论文叙事（区段数/位置/时长），不参与模型前向。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

Segment = Tuple[int, int]  # 左闭右开 [s, e)


# ---------------------------------------------------------------- 基础工具
def zero_rows(x: np.ndarray) -> np.ndarray:
    """(T,D) → (T,) bool，True 表示该行全零（各维绝对值 <= ZERO_ATOL）。"""
    return np.abs(x).max(axis=1) <= C.ZERO_ATOL


def zero_segments(x: np.ndarray) -> List[Segment]:
    """提取全零行连续区段（run-length），返回 [s, e) 列表。"""
    z = zero_rows(x)
    segs: List[Segment] = []
    start = -1
    for i, flag in enumerate(z):
        if flag and start < 0:
            start = i
        elif not flag and start >= 0:
            segs.append((start, i))
            start = -1
    if start >= 0:
        segs.append((start, len(z)))
    return segs


def overlap_segments(a: List[Segment], b: List[Segment]) -> List[Segment]:
    """求两组区段的交集区段（用于跨模态同步缺失判据）。"""
    out: List[Segment] = []
    for s1, e1 in a:
        for s2, e2 in b:
            s, e = max(s1, s2), min(e1, e2)
            if s < e:
                out.append((s, e))
    return out


def nonzero_count(x: np.ndarray) -> int:
    """有效（非全零）位置数。"""
    return int((~zero_rows(x)).sum())


def signal_mask(arr: np.ndarray) -> np.ndarray:
    """(N,T,D) → (N,T) bool（向量化）：True 表示该位置有信号（非全零行）。"""
    return np.abs(arr).max(axis=2) > C.ZERO_ATOL


# ---------------------------------------------------------------- 基线统计
def baseline_stats(audio: np.ndarray, vision: np.ndarray) -> Dict[str, Dict[str, float]]:
    """由附件2 基线（N,50,D）计算逐模态零区段/有效位置分布。"""
    stats: Dict[str, Dict[str, float]] = {}
    for name, arr in (("audio", audio), ("vision", vision)):
        seg_counts = np.asarray([len(zero_segments(arr[i])) for i in range(arr.shape[0])], float)
        nz_counts = np.asarray([nonzero_count(arr[i]) for i in range(arr.shape[0])], float)
        stats[name] = {
            "seg_mean": float(seg_counts.mean()),
            "seg_max": float(seg_counts.max()),
            "nz_mean": float(nz_counts.mean()),
            "nz_std": float(nz_counts.std(ddof=1)),
            "nz_p5": float(np.percentile(nz_counts, C.NONZERO_PCTL)),
            "zero_row_rate": float(np.mean([zero_rows(arr[i]).mean() for i in range(arr.shape[0])])),
        }
    return stats


# ---------------------------------------------------------------- 统计层检测（实测标定版）
def detect_one(audio: np.ndarray, vision: np.ndarray, base: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """对单样本执行检测，返回双档判定与结构统计。

    判据标定来源（t1b_calibrate_detector.py，2026-09-24 实测，n_base=728 / n_a3=30）：
      - 判据1 零区段数：audio 零区段 > 2 —— 基线 P99=2（FP=0%），附件3 命中 90%，唯一强判别特征
      - 判据2 跨模态重合：实测基线 jaccard 已达 0.965（静音与无脸段本就同步），无判别力，降级为描述量
      - 判据3 有效位置：nz_a <= 基线 P5 —— FP≈5%，用于补充召回（捕获"大面积缺失并合并为大区段"的样本）
    操作点：D1 高精度 = 判据1；D2 高召回 = 判据1 或 判据3
    """
    za, zv = zero_rows(audio), zero_rows(vision)
    sa, sv = zero_segments(audio), zero_segments(vision)
    inter, union = int((za & zv).sum()), int((za | zv).sum())
    nz_a, nz_v = int((~za).sum()), int((~zv).sum())
    jaccard = inter / union if union else 1.0
    flag_seg = len(sa) > C.SEG_COUNT_BASE_MAX
    flag_nz = nz_a <= int(base["audio"]["nz_p5"])
    return {
        "seg_a": len(sa), "seg_v": len(sv), "overlap": len(overlap_segments(sa, sv)),
        "jaccard": round(jaccard, 4), "nz_a": nz_a, "nz_v": nz_v,
        "flag_seg": flag_seg, "flag_nz": flag_nz,
        "anomaly": flag_seg,
        "anomaly_hr": flag_seg or flag_nz,
        "miss_positions": int(za.sum()),
    }


def build_model_masks(text_bert: np.ndarray, audio: np.ndarray, vision: np.ndarray) -> np.ndarray:
    """建模层掩码 (3,50)：text=attention_mask；audio/vision=非全零行。"""
    masks = np.zeros((3, C.MAX_POS), dtype=np.bool_)
    masks[0] = text_bert[1].astype(np.bool_)
    masks[1] = ~zero_rows(audio)
    masks[2] = ~zero_rows(vision)
    return masks


# ---------------------------------------------------------------- 人工缺失注入（测试驱动）
# 缺失位置窗口（§6.4 位置维度消融）：头部/中部/尾部各占 30% 位置
SPAN_WINDOWS: Tuple[Tuple[str, float, float], ...] = (
    ("head", 0.0, 0.3),
    ("mid", 0.3, 0.7),
    ("tail", 0.7, 1.0),
    ("random", 0.0, 1.0),
)


def _span_window(span: str) -> Tuple[float, float]:
    """查询位置窗口比例；未知取值回落为全序列。"""
    for name, lo, hi in SPAN_WINDOWS:
        if name == span:
            return lo, hi
    return 0.0, 1.0


def _segment_starts(rng: np.random.Generator, lengths: List[int], span: str) -> List[int]:
    """在位置窗口内为各区段抽取起始位置（每区段消耗一次随机数，保证可比性）。"""
    lo_f, hi_f = _span_window(span)
    lo = int(lo_f * C.MAX_POS)
    hi = int(hi_f * C.MAX_POS)
    starts: List[int] = []
    for length in lengths:
        upper = max(min(hi, C.MAX_POS - length), lo)
        starts.append(int(rng.integers(lo, upper + 1)))
    return starts
def inject_missing(audio: np.ndarray, vision: np.ndarray,
                   amask: np.ndarray, vmask: np.ndarray,
                   rng: np.random.Generator, n_seg_mean: float, seg_len_mean: float) -> None:
    """原地注入 audio/vision 同步缺失区段（时间段级同步），并更新掩码。

    区段数 ~ Poisson(n_seg_mean) 截断 [1, INJECT_SEG_MAX]；
    区段长度 ~ Geometric(1/seg_len_mean) 截断 [1, MAX_POS]。
    text 缺失由调用方按 attention 独立处理。
    """
    n_seg = int(np.clip(rng.poisson(n_seg_mean), 1, C.INJECT_SEG_MAX))
    for _ in range(n_seg):
        length = int(np.clip(rng.geometric(1.0 / max(seg_len_mean, 1.0)), 1, C.MAX_POS))
        start = int(rng.integers(0, max(C.MAX_POS - length + 1, 1)))
        end = min(start + length, C.MAX_POS)
        audio[start:end] = 0.0
        vision[start:end] = 0.0
        amask[start:end] = False
        vmask[start:end] = False


def inject_fraction(audio: np.ndarray, vision: np.ndarray, masks: Dict[str, np.ndarray],
                    rng: np.random.Generator, frac: float, mods: Tuple[int, ...],
                    n_seg: int = 3, span: str = "random") -> None:
    """按目标缺失比例注入连续区段（消融/灵敏度用）。

    mods 为模态索引 {0:text, 1:audio, 2:vision}；audio/vision 特征同步置零，
    text 仅置掩码（缺失位置由缺失嵌入接管，不伪造特征）。
    span 限定缺失位置窗口：random（默认）/ head / mid / tail（§6.4 位置维度）。
    """
    if frac <= 0:
        return
    total = int(round(frac * C.MAX_POS))
    base_len, rem = divmod(max(total, 1), n_seg)
    lengths = [int(np.clip(base_len + (1 if k < rem else 0), 1, C.MAX_POS)) for k in range(n_seg)]
    starts = _segment_starts(rng, lengths, span)
    names = ("text", "audio", "vision")
    for length, start in zip(lengths, starts):
        end = min(start + length, C.MAX_POS)
        for m in mods:
            masks[names[m]][start:end] = False
            if m == 1:
                audio[start:end] = 0.0
            elif m == 2:
                vision[start:end] = 0.0


def calibrate_injection(base: Dict[str, Dict[str, float]], a3_stats: Dict[str, float]) -> Dict[str, float]:
    """由附件3 实测与基线的差值标定注入参数（训练-测试分布一致的关键）。"""
    n_seg_mean = float(np.clip(a3_stats["seg_mean"] - base["audio"]["seg_mean"], 1.0, float(C.INJECT_SEG_MAX)))
    extra_pos = float(max(base["audio"]["nz_mean"] - a3_stats["nz_mean"], 1.0))
    seg_len_mean = float(np.clip(extra_pos / n_seg_mean, 1.0, C.INJECT_GEOM_MEAN_MAX))
    return {"n_seg_mean": n_seg_mean, "seg_len_mean": seg_len_mean, "extra_pos_mean": extra_pos}


# ---------------------------------------------------------------- CLI：基线 + 附件3 检测
def summarize_a3(items: List[Dict[str, Any]]) -> Dict[str, float]:
    """附件3 30 条整体零区段/有效位置统计。"""
    segs = [len(zero_segments(it["audio"])) for it in items]
    nzs = [nonzero_count(it["audio"]) for it in items]
    return {
        "seg_mean": float(np.mean(segs)), "seg_max": float(np.max(segs)),
        "nz_mean": float(np.mean(nzs)), "n": float(len(items)),
    }


def main() -> int:
    from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned

    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    base = baseline_stats(tr["audio"], tr["vision"])
    print("[基线统计 附件2 train]")
    for m, s in base.items():
        print(f"  {m}: 零区段 mean={s['seg_mean']:.2f} max={s['seg_max']:.0f} | "
              f"有效位置 mean={s['nz_mean']:.1f} P5={s['nz_p5']:.0f} | 全零行率={s['zero_row_rate']:.3f}")

    a3 = load_a3_aligned()
    recs = []
    for it in a3:
        d = detect_one(it["audio"], it["vision"], base)
        d["id"] = it["id"]
        recs.append(d)
    df = pd.DataFrame(recs)[["id", "seg_a", "seg_v", "overlap", "jaccard", "nz_a", "nz_v",
                             "flag_seg", "flag_nz", "anomaly", "anomaly_hr", "miss_positions"]]
    df.to_csv(C.DETECT_STATS_CSV, index=False, encoding="utf-8-sig")
    a3s = summarize_a3(a3)
    print(f"\n[附件3 实测] 零区段 mean={a3s['seg_mean']:.2f} max={a3s['seg_max']:.0f} | "
          f"有效位置 mean={a3s['nz_mean']:.1f} | n={int(a3s['n'])}")
    print(f"[检测·附件3] D1(区段数>2) 召回={df['anomaly'].mean():.0%} ({int(df['anomaly'].sum())}/30) | "
          f"D2(或 nz<=P5) 召回={df['anomaly_hr'].mean():.0%} ({int(df['anomaly_hr'].sum())}/30)")

    cal = calibrate_injection(base, a3s)
    print(f"[注入标定] n_seg_mean={cal['n_seg_mean']:.2f} seg_len_mean={cal['seg_len_mean']:.2f} "
          f"extra_pos_mean={cal['extra_pos_mean']:.2f}")

    # 基线误检率（检测器质量验收：判据在无注入样本上的假阳率）
    va = a2_split_to_arrays(a2["valid"])
    n_fp = int(va["audio"].shape[0])
    fp_recs = [detect_one(va["audio"][i], va["vision"][i], base) for i in range(n_fp)]
    fp_df = pd.DataFrame(fp_recs)
    print(f"\n[基线误检 n={n_fp}] D1(区段数>2): {fp_df['anomaly'].mean():.2%} | "
          f"D2(或 nz<=P5): {fp_df['anomaly_hr'].mean():.2%}")

    rows = [{"modality": m, **s} for m, s in base.items()]
    rows.append({"modality": "a3_audio", "seg_mean": a3s["seg_mean"], "seg_max": a3s["seg_max"],
                 "nz_mean": a3s["nz_mean"], "nz_std": float("nan"), "nz_p5": float("nan"),
                 "zero_row_rate": float("nan")})
    pd.DataFrame(rows).to_csv(C.BASELINE_STATS_CSV, index=False, encoding="utf-8-sig")
    print(f"\n产出: {C.BASELINE_STATS_CSV}\n      {C.DETECT_STATS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())