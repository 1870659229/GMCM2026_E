"""Q2-T1b 检测判据标定：用实测数据选择"缺失 vs 自然静音"的判别特征。

背景：t1 初版三判据实测——判据2（跨模态重合）在附件2 基线误检率 100%，
说明基线中静音与无脸段本就同步出现，原判据无判别力。本脚本对所有候选特征
在 附件3（注入集, n=30）与 附件2 valid（基线, n=728）上做分布对比，
并给出满足"基线误检率 < 2% 且召回最高"的规则。

产出：output/q2/tables/t1b_feature_compare.csv、t1b_rule_eval.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2, load_a3_aligned  # noqa: E402
from t1_missing import overlap_segments, zero_rows, zero_segments  # noqa: E402


def sample_features(audio: np.ndarray, vision: np.ndarray) -> Dict[str, float]:
    """单样本判别特征。"""
    za, zv = zero_rows(audio), zero_rows(vision)
    sa, sv = zero_segments(audio), zero_segments(vision)
    inter = int((za & zv).sum())
    union = int((za | zv).sum())
    # 区段边界匹配率：audio 每条零区段是否被 vision 的某零区段高覆盖（IoU>=0.5）
    matched = 0
    for s1, e1 in sa:
        for s2, e2 in sv:
            iou = (min(e1, e2) - max(s1, s2)) / max(max(e1, e2) - min(s1, s2), 1)
            if iou >= 0.5:
                matched += 1
                break
    return {
        "seg_a": float(len(sa)),
        "seg_v": float(len(sv)),
        "jaccard": inter / union if union else 1.0,
        "cov_a": inter / int(za.sum()) if za.sum() else 1.0,
        "run_match": matched / len(sa) if sa else 1.0,
        "nz_a": float((~za).sum()),
        "nz_v": float((~zv).sum()),
        "zero_rate_a": float(za.mean()),
        "n_seg_union": float(len(sa) + len(sv) - len(overlap_segments(sa, sv))),
    }


def collect(audio: np.ndarray, vision: np.ndarray) -> pd.DataFrame:
    """批量提取特征。"""
    return pd.DataFrame([sample_features(audio[i], vision[i]) for i in range(audio.shape[0])])


def eval_rule(base: pd.DataFrame, a3: pd.DataFrame,
              rule: Callable[[pd.DataFrame], np.ndarray]) -> Dict[str, float]:
    """规则在基线与附件3 上的误检/召回。"""
    fp = float(rule(base).mean())
    rec = float(rule(a3).mean())
    return {"fp_rate": fp, "recall": rec}


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    a3 = load_a3_aligned()
    a3_audio = np.stack([it["audio"] for it in a3])
    a3_vision = np.stack([it["vision"] for it in a3])

    base_feat = collect(va["audio"], va["vision"])
    a3_feat = collect(a3_audio, a3_vision)

    print(f"{'feature':>12} | {'baseline mean':>13} {'P95':>7} {'P99':>7} | {'A3 mean':>8} {'A3 min':>7} {'A3 max':>7}")
    for col in base_feat.columns:
        b, a = base_feat[col], a3_feat[col]
        print(f"{col:>12} | {b.mean():13.3f} {b.quantile(0.95):7.3f} {b.quantile(0.99):7.3f} | "
              f"{a.mean():8.3f} {a.min():7.3f} {a.max():7.3f}")

    rules: Dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
        "seg_a>2": lambda d: d["seg_a"] > 2,
        "seg_v>7(P99)": lambda d: d["seg_v"] > 7,
        "jaccard>=0.9": lambda d: d["jaccard"] >= 0.9,
        "jaccard>=0.95": lambda d: d["jaccard"] >= 0.95,
        "cov_a>=0.9": lambda d: d["cov_a"] >= 0.9,
        "run_match>=0.99": lambda d: d["run_match"] >= 0.99,
        "nz_a<10(mean-1sig)": lambda d: d["nz_a"] < 10.5,
        "seg_a>2 & jaccard>=0.9": lambda d: (d["seg_a"] > 2) & (d["jaccard"] >= 0.9),
        "seg_a>2 & run_match>=0.99": lambda d: (d["seg_a"] > 2) & (d["run_match"] >= 0.99),
        "jaccard>=0.9 & run_match>=0.99": lambda d: (d["jaccard"] >= 0.9) & (d["run_match"] >= 0.99),
        "seg_a>2 | run_match>=0.99": lambda d: (d["seg_a"] > 2) | (d["run_match"] >= 0.99),
        "all3(seg>2,jac,nz)": lambda d: (d["seg_a"] > 2) & (d["jaccard"] >= 0.9) & (d["nz_a"] < 10.5),
    }
    rows = []
    for name, rule in rules.items():
        r = eval_rule(base_feat, a3_feat, rule)
        rows.append({"rule": name, **r})
    rdf = pd.DataFrame(rows).sort_values(["fp_rate", "recall"], ascending=[True, False])
    print("\n规则评估（按基线误检率升序）:")
    print(rdf.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    base_feat.assign(group="baseline").to_csv(C.TABLE_DIR / "t1b_feature_compare.csv",
                                              index=False, encoding="utf-8-sig")
    a3_feat.assign(group="a3").to_csv(C.TABLE_DIR / "t1b_feature_compare_a3.csv",
                                      index=False, encoding="utf-8-sig")
    rdf.to_csv(C.TABLE_DIR / "t1b_rule_eval.csv", index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())