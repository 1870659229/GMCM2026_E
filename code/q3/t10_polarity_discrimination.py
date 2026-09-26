"""Q3-T10 分极性模态作用差异 + 归因量判别力对比。

对应赛题 四(一)4.(3)「三模态作用差异对比分析」与 §7.2 归因方案选型论证。

**Part A 分极性模态作用差异**（原解释卡只给整体均值 文本0.828/视觉0.142/语音0.030，
所有样本都"文本主导"，掩盖了极性间差异）：

| 口径 | 样本 | 分组依据 | 说明 |
|---|---|---|---|
| 主 | 附件2 验证集 150 条抽样（`t4_leave_one_out_perturbation.csv` 的 `valid_index`） | **真实标签** | 避免"用预测极性分组解释预测"的循环论证 |
| 辅 | 附件4 20 条（无标签） | 预测极性 | 与提交的解释卡口径一致 |

每组给出三模态作用程度均值 + 按样本重采样的 bootstrap 95% CI，并对每个模态做
**标签置换检验**（omnibus，5000 次）：H0 = 该模态作用程度在三个极性组间同分布。

**Part B 归因量判别力对比**（回答"为什么不用注意力权重"，把定性说法变成量化对照）：
在同一批 150 条样本上比较四种候选归因量的**逐样本极差 max−min**（模态区分度）：

  (i)  `attention_mass` 跨模态注意力质量聚合（§7.2 原方案；行 softmax 使其恒为 1/3）
  (ii) `gate`            动态门控权重
  (iii) `grad`           rollout × gradient（梯度层，现方案的交叉验证层）
  (iv) `occlusion`       逐位置遮蔽敏感度（现方案，作为参照）

另报各候选量与 occlusion 的**主模态一致率**与 Spearman；`occlusion` 在本脚本内全量复算，
与已有 CSV 的 `contrib_*` 逐条比对，作为口径一致性校验。

⚠️ 口径校正：本脚本先自检"哪个主干能复现已有的 `contrib_*` 列"，
避免 Part B 与已有产物用了不同权重（`t3/t4/t7` 走 `load_trunk()` 缺省 = `mat_full.pt`）。

产出：output/q3/tables/t10_polarity_contribution.csv、t10_discrimination.csv、
      t10_sample_level.csv、t10_permutation.csv、
      output/q3/figures/fig_q3_polarity_contribution.png、fig_q3_discrimination.png、
      output/q3/t10_summary.json
运行：python code/q3/t10_polarity_discrimination.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import academic_style as ST  # noqa: E402
import config as C  # noqa: E402
import t5_full as F  # noqa: E402
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402
from t2_attribution import Attributor, load_trunk  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t10_polarity")

ST.apply()

# ---------------------------------------------------------------- 常量
N_BOOT = 2000                     # bootstrap 重采样次数（按样本维）
N_PERM = 5000                     # 置换检验次数
CI_LO, CI_HI = 2.5, 97.5          # 百分位区间（%）
PROBE_N = 3                       # 主干自检样本数
PROBE_TOL = 5e-3                  # 主干自检容差（归一化作用程度）
POLARITY_ORDER: Tuple[str, ...] = ("Negative", "Neutral", "Positive")
CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("attention_mass", "跨模态注意力质量（原方案）"),
    ("gate", "动态门控权重"),
    ("grad", "梯度层 rollout×梯度"),
    ("occlusion", "遮蔽敏感度（现方案）"),
)
# 读表须知：attention_mass 与 gate 近均匀，`argmax_agree`/`spearman` 会因并列值取首元素
# 而产生"看似很高"的假象，只有 `mean_range`（模态区分度）是可读量。
CANDIDATE_NOTE: Dict[str, str] = {
    "attention_mass": "行 softmax 恒等式 ⇒ 恒为 1/3，区分度恒 0；一致率/Spearman 列是并列取首元素的假象，不可读",
    "gate": "实测近均匀（可用率差异被训练抹平）；一致率列同样含并列假象",
    "grad": "梯度层，与因果层互为交叉验证（Spearman 0.91）",
    "occlusion": "现方案参照（自身一致率恒为 1）",
}
POLY_COLOR: Dict[str, str] = {"Negative": ST.COLOR["audio"], "Neutral": ST.COLOR["neutral"],
                              "Positive": ST.COLOR["text"]}
TICK_SHORT: Dict[str, str] = {
    "attention_mass": "注意力质量", "gate": "门控权重",
    "grad": "梯度层", "occlusion": "遮蔽敏感度",
}
FIG_ASPECT = 1.15


# ---------------------------------------------------------------- 统计工具
def boot_ci(values: np.ndarray, rng: np.random.Generator,
            n_boot: int = N_BOOT) -> Tuple[float, float]:
    """按样本维有放回重采样，返回均值的 bootstrap 百分位区间。"""
    if values.size == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, CI_LO)), float(np.percentile(means, CI_HI))


def perm_test(groups: Sequence[np.ndarray], all_values: np.ndarray,
              rng: np.random.Generator, n_perm: int = N_PERM) -> float:
    """标签置换检验（omnibus）：统计量 = 组均值的加权方差，H0 为组间同分布。"""
    sizes = [g.size for g in groups]
    if min(sizes) == 0 or len(groups) < 2:
        return float("nan")

    def stat(vals: np.ndarray) -> float:
        means, upto = [], 0
        for n in sizes:
            means.append(vals[upto:upto + n].mean())
            upto += n
        return float(np.var(np.asarray(means)))

    observed = stat(all_values)
    count = 0
    for _ in range(n_perm):
        if stat(rng.permutation(all_values)) >= observed:
            count += 1
    return (count + 1) / (n_perm + 1)


def modality_range(row: Dict[str, float], prefix: str) -> float:
    """逐样本模态区分度 = max − min。"""
    vals = [row[f"{prefix}_{m}"] for m in C.MODALITIES]
    return float(max(vals) - min(vals))


def spearman3(a: Sequence[float], b: Sequence[float]) -> float:
    """3 点 Spearman：秩相关的等价式 1 − 6Σd²/(n(n²−1))。"""
    ra = np.argsort(np.argsort(np.asarray(a, dtype=np.float64)))
    rb = np.argsort(np.argsort(np.asarray(b, dtype=np.float64)))
    d2 = float(((ra - rb) ** 2).sum())
    n = len(a)
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


# ---------------------------------------------------------------- Part A
def polarity_table(df: pd.DataFrame, label_col: str, dataset: str,
                   rng: np.random.Generator) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """按 label_col 分组统计三模态作用程度（均值 + bootstrap CI + 置换检验）。"""
    rows: List[Dict[str, Any]] = []
    perms: List[Dict[str, Any]] = []
    all_vals = {m: df[f"contrib_{m}"].to_numpy(dtype=np.float64) for m in C.MODALITIES}
    for pol in POLARITY_ORDER:
        sub = df[df[label_col] == pol]
        if sub.empty:
            continue
        row: Dict[str, Any] = {
            "dataset": dataset, "group_key": label_col, "polarity": pol,
            "polarity_cn": ST.CLASS_CN.get(pol, pol), "n": int(len(sub)),
        }
        for m in C.MODALITIES:
            v = sub[f"contrib_{m}"].to_numpy(dtype=np.float64)
            lo, hi = boot_ci(v, rng)
            row[f"contrib_{m}"] = round(float(v.mean()), 4)
            row[f"ci_low_{m}"] = round(lo, 4)
            row[f"ci_high_{m}"] = round(hi, 4)
        main = sub["main_modality"].value_counts(normalize=True)
        row["main_modality_share"] = {k: round(float(v), 3) for k, v in main.items()}
        rows.append(row)
    groups = {m: [df.loc[df[label_col] == p, f"contrib_{m}"].to_numpy(dtype=np.float64)
                  for p in POLARITY_ORDER] for m in C.MODALITIES}
    for m in C.MODALITIES:
        gs = [g for g in groups[m] if g.size]
        p_val = perm_test(gs, np.concatenate(gs), rng) if len(gs) >= 2 else float("nan")
        perms.append({"dataset": dataset, "modality": m, "p_perm": round(p_val, 4),
                      "n": int(sum(g.size for g in gs))})
    return pd.DataFrame(rows), perms


# ---------------------------------------------------------------- Part B
def attention_mass(attn: Dict[str, torch.Tensor], valid: Dict[str, np.ndarray]
                   ) -> Dict[str, float]:
    """跨模态注意力质量聚合（§7.2 原方案）：源模态 s 收到的注意力质量，按模态归一。

    注意：每条跨模态路径的 key 只来自**一个**源模态，行 softmax 使该路径行和为 1，
    故"源模态收到的质量"恒为 1 ⇒ 归一化必然得 (1/3,1/3,1/3)。此处如实计算以给出实测对照。
    """
    raw: Dict[str, float] = {}
    for s in C.MODALITIES:
        vals: List[float] = []
        for key, w in attn.items():
            tgt, src = key.split("->")
            if src != s:
                continue
            rows = torch.as_tensor(valid[tgt][None], dtype=torch.bool)[0].to(w.dtype)
            cols = torch.as_tensor(valid[s][None], dtype=torch.bool)[0].to(w.dtype)
            total = float((w[0] * rows.unsqueeze(-1) * cols.unsqueeze(0)).sum().item())
            cnt = float(rows.sum().item())
            vals.append(total / cnt if cnt > 0 else 0.0)
        raw[s] = float(np.mean(vals)) if vals else 0.0
    tot = sum(raw.values())
    if tot <= 0:
        return {s: 1.0 / len(C.MODALITIES) for s in C.MODALITIES}
    return {s: raw[s] / tot for s in C.MODALITIES}


def forward_candidates(probe: Attributor, feats: Dict[str, np.ndarray],
                       masks: Dict[str, np.ndarray]) -> Dict[str, float]:
    """单次 no_grad 前向取跨模态注意力质量（门控/梯度/遮蔽敏感度由 explain() 给出）。"""
    t_feats = {m: torch.as_tensor(np.asarray(feats[m])[None], dtype=torch.float32)
               for m in C.MODALITIES}
    t_masks = {m: torch.as_tensor(np.asarray(masks[m])[None], dtype=torch.bool)
               for m in C.MODALITIES}
    with torch.no_grad():
        out = probe.model(t_feats, t_masks, need_attn=True)
    valid = {m: np.asarray(masks[m], dtype=bool) for m in C.MODALITIES}
    return attention_mass(out["attn"], valid)


def detect_trunk(va: Dict[str, Any], probe_df: pd.DataFrame) -> Tuple[Path, Dict[str, Any]]:
    """自检：选出能复现已有 contrib_* 列的主干权重。"""
    report: Dict[str, Any] = {}
    best_ckpt, best_diff = C.FULL_CKPT, float("inf")
    for name, ckpt in (("mat_full", C.FULL_CKPT), ("mat_q3_noaug", C.Q3_NOAUG_CKPT)):
        if not ckpt.is_file():
            report[name] = {"exists": False}
            continue
        probe = Attributor(load_trunk(ckpt))
        diffs: List[float] = []
        try:
            for _, row in probe_df.head(PROBE_N).iterrows():
                i = int(row["valid_index"])
                feats = {m: va[m][i] for m in C.MODALITIES}
                masks = {m: va["masks"][m][i] for m in C.MODALITIES}
                res = probe.explain(feats, masks)
                diffs.extend(abs(res["contribution"][k] - float(row[f"contrib_{m}"]))
                             for k, m in enumerate(C.MODALITIES))
        finally:
            probe.close()
        mx = float(max(diffs)) if diffs else float("inf")
        report[name] = {"exists": True, "max_abs_diff": round(mx, 6)}
        if mx < best_diff:
            best_ckpt, best_diff = ckpt, mx
    report["chosen"] = best_ckpt.name
    report["matched"] = bool(best_diff <= PROBE_TOL)
    return best_ckpt, report


# ---------------------------------------------------------------- 出图
def fig_polarity(tab: pd.DataFrame, out: Path) -> None:
    """分极性三模态作用程度对比（两面板：真实标签 / 预测极性）。"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=ST.grid(1, 2, aspect=FIG_ASPECT))
    panels = (("valid150_true", "(a) 验证集 150 条（真实标签）"),
              ("a4_20_pred", "(b) 附件4 20 条（预测极性）"))
    width = 0.26
    for ax, (dname, title) in zip(axes, panels):
        sub = tab[tab["dataset"] == dname]
        if sub.empty:
            continue
        x = np.arange(len(sub))
        for k, m in enumerate(C.MODALITIES):
            vals = sub[f"contrib_{m}"].to_numpy(dtype=float)
            err = np.vstack([vals - sub[f"ci_low_{m}"].to_numpy(dtype=float),
                             sub[f"ci_high_{m}"].to_numpy(dtype=float) - vals])
            ax.bar(x + (k - 1) * width, vals, width, yerr=err, capsize=1.8,
                   color=ST.MODALITY_COLOR[m], edgecolor=ST.FRAME_COLOR, linewidth=0.5,
                   error_kw={"elinewidth": 0.7, "ecolor": ST.FRAME_COLOR},
                   label=ST.MODALITY_CN[m])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.polarity_cn}\nn={r.n}" for r in sub.itertuples()])
        ax.set_ylim(0, 1.0)
        ST.panel_label(ax, title)
        ST.style_axes(ax)
    axes[0].set_ylabel("模态作用程度")
    fig.tight_layout()
    ST.legend_below(fig, *axes[0].get_legend_handles_labels(), ncol=3)
    ST.save_png(fig, out)


def fig_discrimination(sample: pd.DataFrame, out: Path) -> None:
    """归因量判别力对比：(a) 平均极差 + 95% CI；(b) 逐样本极差分布。"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=ST.grid(1, 2, aspect=FIG_ASPECT))
    names = [c for c, _ in CANDIDATES]
    rng = np.random.default_rng(C.SEED)
    means, los, his = [], [], []
    for c in names:
        v = sample[f"range_{c}"].to_numpy(dtype=float)
        lo, hi = boot_ci(v, rng)
        means.append(float(v.mean()))
        los.append(lo)
        his.append(hi)
    x = np.arange(len(names))
    ticks = [TICK_SHORT[c] for c in names]
    colors = [ST.COLOR["neutral"], ST.COLOR["sand"], ST.COLOR["accent"], ST.COLOR["text"]]
    axes[0].bar(x, means, 0.58, yerr=np.vstack([np.array(means) - los,
                                                np.array(his) - np.array(means)]),
                capsize=2.0, color=colors, edgecolor=ST.FRAME_COLOR, linewidth=0.5,
                error_kw={"elinewidth": 0.7, "ecolor": ST.FRAME_COLOR})
    for xi, v in zip(x, means):
        axes[0].text(xi, v + 0.03, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=ST.NOTE_FONT_SIZE)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ticks)
    axes[0].set_ylim(0, max(0.85, max(his) + 0.12))
    axes[0].set_ylabel("逐样本模态区分度 max−min")
    ST.panel_label(axes[0], "(a) 模态区分度（均值 + 95% CI）")
    ST.style_axes(axes[0])

    # (b) 逐样本分布：注意力类量的分布压在 0 附近，遮蔽敏感度抬到 0.8 —— 线性轴即可读出悬殊
    data = [sample[f"range_{c}"].to_numpy(dtype=float) for c in names]
    bp = axes[1].boxplot(data, vert=False, widths=0.55, patch_artist=True,
                         flierprops={"marker": ".", "markersize": 2,
                                     "markerfacecolor": ST.COLOR["faint"],
                                     "markeredgecolor": ST.COLOR["faint"]},
                         medianprops={"color": ST.COLOR["ink"], "linewidth": 0.9})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(ST.FRAME_COLOR)
        patch.set_linewidth(0.5)
    axes[1].set_yticks(np.arange(1, len(names) + 1))
    axes[1].set_yticklabels(ticks)
    axes[1].set_xlim(-0.02, max(0.9, max(float(np.max(v)) for v in data) + 0.05))
    axes[1].set_xlabel("逐样本模态区分度 max−min")
    ST.panel_label(axes[1], "(b) 区分度分布（逐样本）")
    ST.style_axes(axes[1], grid_axis="x")
    fig.tight_layout()
    ST.save_png(fig, out)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="Q3 分极性模态作用差异 + 归因量判别力对比")
    ap.add_argument("--figs-only", action="store_true", help="只用已有 CSV 重绘图表（跳过归因复算）")
    args = ap.parse_args()
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    C.Q3_FIG_DIR.mkdir(parents=True, exist_ok=True)
    polar_csv = C.Q3_TABLE_DIR / "t10_polarity_contribution.csv"
    sample_csv = C.Q3_TABLE_DIR / "t10_sample_level.csv"
    if args.figs_only:
        fig_polarity(pd.read_csv(polar_csv),
                     C.Q3_FIG_DIR / "fig_q3_polarity_contribution.png")
        fig_discrimination(pd.read_csv(sample_csv),
                           C.Q3_FIG_DIR / "fig_q3_discrimination.png")
        logger.info("仅重绘图表完成（未重算归因）")
        return 0
    rng = np.random.default_rng(C.SEED)

    perturb = pd.read_csv(C.Q3_PERTURB_CSV)
    explain = pd.read_csv(C.Q3_EXPLAIN_CSV, dtype={"id": str})
    logger.info("读入扰动明细 %d 行、解释卡 %d 行", len(perturb), len(explain))

    # ---- Part A：真实标签（验证集 150 条）
    a2 = load_a2()
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(va)
    true_cls = va["cls"][perturb["valid_index"].to_numpy(dtype=int)]
    va_df = perturb.copy()
    va_df["polarity"] = [C.CLASS_NAMES[int(c)] for c in true_cls]
    a4_df = explain.rename(columns={"pred_polarity": "polarity"}).copy()

    tab_a, perm_a = polarity_table(va_df, "polarity", "valid150_true", rng)
    tab_b, perm_b = polarity_table(a4_df, "polarity", "a4_20_pred", rng)
    polar = pd.concat([tab_a, tab_b], ignore_index=True)
    polar.to_csv(C.Q3_TABLE_DIR / "t10_polarity_contribution.csv",
                 index=False, encoding="utf-8-sig")
    perm_df = pd.DataFrame(perm_a + perm_b)
    perm_df.to_csv(C.Q3_TABLE_DIR / "t10_permutation.csv", index=False, encoding="utf-8-sig")
    logger.info("Part A 完成：\n%s", polar.drop(columns=["main_modality_share"]).to_string(index=False))

    # ---- Part B：主干自检 + 四候选量判别力
    trunk, probe_report = detect_trunk(va, perturb)
    logger.info("主干自检：%s", probe_report)
    probe = Attributor(load_trunk(trunk))
    rows: List[Dict[str, Any]] = []
    occ_diff: List[float] = []
    try:
        for n, (_, row) in enumerate(perturb.iterrows(), start=1):
            i = int(row["valid_index"])
            feats = {m: va[m][i] for m in C.MODALITIES}
            masks = {m: va["masks"][m][i] for m in C.MODALITIES}
            res = probe.explain(feats, masks)
            a_mass = forward_candidates(probe, feats, masks)
            rec: Dict[str, Any] = {
                "valid_index": i,
                "true_polarity": C.CLASS_NAMES[int(true_cls[n - 1])],
                "pred_polarity": C.CLASS_NAMES[int(row["pred_cls"])],
            }
            for k, m in enumerate(C.MODALITIES):
                rec[f"attention_mass_{m}"] = round(a_mass[m], 6)
                rec[f"gate_{m}"] = round(float(res["gate"][m]), 6)
                rec[f"grad_{m}"] = round(float(res["contribution_grad"][k]), 6)
                rec[f"occlusion_{m}"] = round(float(res["contribution"][k]), 6)
                occ_diff.append(abs(float(res["contribution"][k]) - float(row[f"contrib_{m}"])))
            for name, _ in CANDIDATES:
                rec[f"range_{name}"] = round(modality_range(rec, name), 6)
            occ = [rec[f"occlusion_{m}"] for m in C.MODALITIES]
            occ_arg = int(np.argmax(occ))
            for name, _ in CANDIDATES:
                vals = [rec[f"{name}_{m}"] for m in C.MODALITIES]
                rec[f"agree_{name}"] = int(int(np.argmax(vals)) == occ_arg)
                rec[f"spearman_{name}"] = round(spearman3(vals, occ), 4)
            rows.append(rec)
            if n % 50 == 0:
                logger.info("Part B 进度 %d/%d", n, len(perturb))
    finally:
        probe.close()
    logger.info("复算遮蔽敏感度 vs 已有 CSV 的最大偏差 = %.2e（校验口径一致）", max(occ_diff))

    sample = pd.DataFrame(rows)
    sample.to_csv(C.Q3_TABLE_DIR / "t10_sample_level.csv", index=False, encoding="utf-8-sig")

    disc_rows: List[Dict[str, Any]] = []
    for name, label in CANDIDATES:
        v = sample[f"range_{name}"].to_numpy(dtype=float)
        lo, hi = boot_ci(v, rng)
        disc_rows.append({
            "candidate": name, "label": label,
            "mean_range": round(float(v.mean()), 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "median_range": round(float(np.median(v)), 4),
            "argmax_agree": round(float(sample[f"agree_{name}"].mean()), 4),
            "mean_spearman": round(float(sample[f"spearman_{name}"].mean()), 4),
            "note": CANDIDATE_NOTE[name],
        })
    disc = pd.DataFrame(disc_rows)
    disc.to_csv(C.Q3_TABLE_DIR / "t10_discrimination.csv", index=False, encoding="utf-8-sig")
    logger.info("Part B 完成：\n%s", disc.to_string(index=False))

    # ---- 出图
    fig_polarity(polar, C.Q3_FIG_DIR / "fig_q3_polarity_contribution.png")
    fig_discrimination(sample, C.Q3_FIG_DIR / "fig_q3_discrimination.png")

    summary: Dict[str, Any] = {
        "part_a": {
            "valid150_true": tab_a.drop(columns=["main_modality_share"]).to_dict("records"),
            "a4_20_pred": tab_b.drop(columns=["main_modality_share"]).to_dict("records"),
            "permutation": perm_a + perm_b,
        },
        "part_b": {"trunk_check": probe_report, "n": int(len(sample)),
                   "discrimination": disc_rows},
    }
    (C.Q3_OUT_DIR / "t10_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("汇总 → %s", C.Q3_OUT_DIR / "t10_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
