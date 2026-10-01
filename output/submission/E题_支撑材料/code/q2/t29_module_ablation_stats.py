"""Q2-T29 模块贡献的多随机种子 + 配对 bootstrap 显著性检验。

**回答的问题**：E（缺失嵌入）／G（动态门控）／C（掩码训练）三个模块各自值多少？
在**完整输入精度**上读不出来时，它在**缺失敏感度**上值多少？

数据来源：`output/q2/t28_module_seeds/{group}_s{seed}.npz|csv`（t28 产出，含逐样本预测）。

四组对照（以 G1 为共同参照，与 t11 的分解口径一致）：
  E   = G1 − G0      缺失嵌入
  C   = G2 − G1      掩码训练（数据层）
  G   = G3 − G1      动态门控（结构层）
  C×G = G4 − G1      完整主干相对"仅缺失嵌入"

**统计口径**（三级不确定性，逐级如实报告）：
  1. **样本维**：按验证集 728 条有放回重采样 2000 次，两臂用**同一重采样索引**（配对），
     且每个种子内配对 → 消除样本难度差异；
  2. **种子维**：3 个种子各得一个对照值，报告 mean ± sd（df=2，样本量很小，须如实标注）；
  3. 两者的合并 CI：bootstrap 内部先跨种子平均，得到"种子平均对照"的样本维 CI。

敏感度定义（与 t23 口径一致）：
  ΔMetric(r) = Metric(完整输入) − Metric(该缺失条件下)
  头部指标取 r=0.7、**4 个非退化组合**（T/TA/TV/TAV，即含文本缺失；t23 实测 A/V/AV 可忽略）的均值。

产出：output/q2/tables/t29_module_contrib_conditions.csv、t29_module_sensitivity.csv、
      t29_scenario_seeds.csv、output/q2/t29_module_ablation_stats.json、
      output/q2/figures/fig_q2_module_sensitivity.png、fig_q2_module_contribution.png
运行：python code/q2/t29_module_ablation_stats.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1]))   # code/ 根目录（共享样式模块）

import academic_style as ST  # noqa: E402
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t29_stats")

ST.apply()

SEED_DIR = C.OUT_DIR / "t28_module_seeds"
GROUPS: Tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4")
GROUP_LABEL: Dict[str, str] = {
    "G0": "G0 无模块", "G1": "G1 +缺失嵌入", "G2": "G2 +掩码训练",
    "G3": "G3 +动态门控", "G4": "G4 完整主干",
}
CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("E_missing_embed", "G1", "G0"),
    ("C_mask_training", "G2", "G1"),
    ("G_dynamic_gate", "G3", "G1"),
    ("CxG_joint", "G4", "G1"),
    # 项目原先引用的口径："缺失增强在完整输入上是净收益"（0.6484 vs 0.6374，单种子）即此对照
    ("C_given_G", "G4", "G3"),
)
CONTRAST_CN: Dict[str, str] = {
    "E_missing_embed": "缺失嵌入 E", "C_mask_training": "掩码训练 C",
    "G_dynamic_gate": "动态门控 G", "CxG_joint": "完整主干 (C×G)",
    "C_given_G": "掩码训练 C（在门控之上）",
    "vs_impute_zero": "完整主干 vs 零填充", "vs_impute_mean": "完整主干 vs 均值补全",
    "vs_impute_linear": "完整主干 vs 线性插值",
    "cap_up": "升档 256×2 层（vs 现役）", "cap_down": "现役 vs 降档 64×1 层",
}
NON_DEGENERATE: Tuple[str, ...] = ("T", "TA", "TV", "TAV")   # 含文本缺失；A/V/AV 可忽略（t23）
RATIOS: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)
HEAD_RATIO = 0.7                       # 头部指标取最重缺失率
N_BOOT = 2000
CI_LO, CI_HI = 2.5, 97.5
SEED = 42
WIN_FACTOR = 1.5                       # 判赢门槛：Δ ≥ 1.5× 参照组种子标准差
METRICS: Tuple[str, ...] = ("acc", "pearson", "mae")
FIG_ASPECT = 1.05
# 补全基线臂（t30 产出，与模块消融同一 npz/csv 格式，一并装载参与对比）
IMPUTE_DIR = C.OUT_DIR / "t30_imputation"
IMPUTE_GROUPS: Tuple[str, ...] = ("IMP_zero", "IMP_mean", "IMP_linear")
IMPUTE_LABEL: Dict[str, str] = {
    "IMP_zero": "零填充（不补）", "IMP_mean": "均值补全", "IMP_linear": "线性插值补全",
}
# t29 在模块对照之外追加"缺失感知 vs 补全"的对照（G4 = 完整主干）
IMPUTE_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("vs_impute_zero", "G4", "IMP_zero"),
    ("vs_impute_mean", "G4", "IMP_mean"),
    ("vs_impute_linear", "G4", "IMP_linear"),
)
# 容量档位臂（t31 产出，同格式；CAP_128L1 权重复用 G4，即现役配置）
CAP_DIR = C.OUT_DIR / "t31_capacity"
CAP_GROUPS: Tuple[str, ...] = ("CAP_64L1", "CAP_128L1", "CAP_256L2")
CAP_LABEL: Dict[str, str] = {
    "CAP_64L1": "降档 0.45M（64 维×1 层）", "CAP_128L1": "现役 1.36M（128×1 层）",
    "CAP_256L2": "升档 5.4M（256×2 层）",
}
CAP_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    ("cap_up", "CAP_256L2", "CAP_128L1"),
    ("cap_down", "CAP_128L1", "CAP_64L1"),
)


# ---------------------------------------------------------------- 数据装载
def load_runs() -> Dict[str, Dict[int, Dict[str, Any]]]:
    """{group: {seed: {npz, csv}}}；扫描模块消融/补全基线/容量档位三个目录，缺文件的种子自动跳过。"""
    runs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for group in GROUPS + IMPUTE_GROUPS + CAP_GROUPS:
        for root in (SEED_DIR, IMPUTE_DIR, CAP_DIR):
            for npz in sorted(root.glob(f"{group}_s*.npz")):
                seed = int(npz.stem.split("_s")[1])
                csv = npz.with_suffix(".csv")
                if not csv.is_file():
                    logger.warning("缺配套指标表 %s，跳过", csv.name)
                    continue
                runs.setdefault(group, {})[seed] = {
                    "npz": dict(np.load(npz)), "csv": pd.read_csv(csv)}
    return runs


def metric_of(name: str, reg: np.ndarray, cls: np.ndarray,
              cls_true: np.ndarray, reg_true: np.ndarray,
              idx: np.ndarray) -> float:
    """在给定样本索引上计算指标（单次，用于点估计）。"""
    return float(boot_metrics(name, reg, cls, cls_true, reg_true,
                              idx[None, :])[0])


def boot_metrics(name: str, reg: np.ndarray, cls: np.ndarray,
                 cls_true: np.ndarray, reg_true: np.ndarray,
                 idx: np.ndarray) -> np.ndarray:
    """向量化：一次算出 B 组重采样样本上的指标（idx 形状 (B, n)）。"""
    if name == "acc":
        return (cls[idx] == cls_true[idx]).mean(axis=1)
    if name == "mae":
        return np.abs(reg[idx] - reg_true[idx]).mean(axis=1)
    if name == "pearson":
        x = reg[idx].astype(np.float64)
        y = reg_true[idx].astype(np.float64)
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        den = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
        num = (x * y).sum(axis=1)
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    raise KeyError(name)


def cond_index(npz: Dict[str, Any]) -> Dict[str, int]:
    return {str(c): i for i, c in enumerate(npz["cond"])}


# ---------------------------------------------------------------- 逐条件多seed汇总
def scenario_table(runs: Dict[str, Dict[int, Dict[str, Any]]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for group, by_seed in runs.items():
        for seed, run in by_seed.items():
            for r in run["csv"].itertuples():
                rows.append({"group": group, "seed": seed, "condition": r.condition,
                             "ratio": r.ratio, "combo": r.combo, "span": r.span,
                             "acc": r.acc, "f1_macro": r.f1_macro,
                             "f1_weighted": r.f1_weighted, "mae": r.mae,
                             "pearson": r.pearson})
    df = pd.DataFrame(rows)
    agg = (df.groupby(["group", "condition", "ratio", "combo", "span"], as_index=False)
             .agg(n_seeds=("seed", "nunique"),
                  acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                  pearson_mean=("pearson", "mean"), pearson_sd=("pearson", "std"),
                  mae_mean=("mae", "mean"), mae_sd=("mae", "std")))
    return agg.round(6)


# ---------------------------------------------------------------- 配对 bootstrap
def paired_bootstrap(runs: Dict[str, Dict[int, Dict[str, Any]]], arm: str, ref: str,
                     cond: str, metric: str, rng: np.random.Generator,
                     n_boot: int = N_BOOT) -> Dict[str, Any]:
    """两臂在同一批样本上的配对 bootstrap（跨种子平均后取 CI）。"""
    common = sorted(set(runs.get(arm, {})) & set(runs.get(ref, {})))
    if not common:
        return {"n_seeds": 0}
    n = runs[arm][common[0]]["npz"]["true_reg"].size
    idx = rng.integers(0, n, size=(n_boot, n))
    full = np.arange(n)[None, :]
    deltas, accum = [], np.zeros(n_boot, dtype=np.float64)
    for seed in common:
        a, b = runs[arm][seed]["npz"], runs[ref][seed]["npz"]
        ia, ib = cond_index(a).get(cond), cond_index(b).get(cond)
        if ia is None or ib is None:
            return {"n_seeds": 0}
        accum += (boot_metrics(metric, a["reg"][ia], a["cls"][ia],
                               a["true_cls"], a["true_reg"], idx)
                  - boot_metrics(metric, b["reg"][ib], b["cls"][ib],
                                 b["true_cls"], b["true_reg"], idx))
        deltas.append(float(boot_metrics(metric, a["reg"][ia], a["cls"][ia],
                                         a["true_cls"], a["true_reg"], full)[0]
                            - boot_metrics(metric, b["reg"][ib], b["cls"][ib],
                                           b["true_cls"], b["true_reg"], full)[0]))
    acc = accum / len(common)
    return {
        "n_seeds": len(common),
        "delta_mean": round(float(np.mean(deltas)), 6),
        "delta_seed_sd": round(float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0, 6),
        "ci_low": round(float(np.percentile(acc, CI_LO)), 6),
        "ci_high": round(float(np.percentile(acc, CI_HI)), 6),
        "p_gt0": round(float((acc > 0).mean()), 4),
        "per_seed": [round(float(d), 6) for d in deltas],
    }


def sensitivity_table(runs: Dict[str, Dict[int, Dict[str, Any]]]) -> pd.DataFrame:
    """每 (group, seed) 的缺失敏感度：ΔMetric(r)，及 r=0.7 的头部指标。"""
    rows: List[Dict[str, Any]] = []
    for group, by_seed in runs.items():
        for seed, run in by_seed.items():
            ci = cond_index(run["npz"])
            npz = run["npz"]
            base_acc = metric_of("acc", npz["reg"][ci["complete"]], npz["cls"][ci["complete"]],
                                 npz["true_cls"], npz["true_reg"], np.arange(npz["true_reg"].size))
            base_p = metric_of("pearson", npz["reg"][ci["complete"]], npz["cls"][ci["complete"]],
                               npz["true_cls"], npz["true_reg"], np.arange(npz["true_reg"].size))
            row: Dict[str, Any] = {"group": group, "seed": seed,
                                   "complete_acc": round(base_acc, 6),
                                   "complete_pearson": round(base_p, 6)}
            full = np.arange(npz["true_reg"].size)
            for r in RATIOS:
                d_p, d_a = [], []
                for combo in NON_DEGENERATE:
                    key = f"{combo}_r{int(r * 100)}_random"
                    if key not in ci:
                        continue
                    p = metric_of("pearson", npz["reg"][ci[key]], npz["cls"][ci[key]],
                                  npz["true_cls"], npz["true_reg"], full)
                    a = metric_of("acc", npz["reg"][ci[key]], npz["cls"][ci[key]],
                                  npz["true_cls"], npz["true_reg"], full)
                    d_p.append(base_p - p)
                    d_a.append(base_acc - a)
                row[f"dpearson_r{int(r * 100)}"] = round(float(np.mean(d_p)), 6) if d_p else None
                row[f"dacc_r{int(r * 100)}"] = round(float(np.mean(d_a)), 6) if d_a else None
            rows.append(row)
    cols = (["group", "seed", "complete_acc", "complete_pearson"]
            + [f"dpearson_r{int(r * 100)}" for r in RATIOS]
            + [f"dacc_r{int(r * 100)}" for r in RATIOS])
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------- 出图
def fig_module_ablation(sens: pd.DataFrame, contrib: pd.DataFrame, out: Path) -> None:
    """(a) 五组 ΔPearson 随缺失率；(b) 四模块贡献：完整输入 vs 文本缺失 70% 两口径。"""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=ST.grid(1, 2, aspect=FIG_ASPECT))

    # ---- (a) 敏感度曲线
    handle = []
    for k, g in enumerate(GROUPS):
        sub = sens[sens["group"] == g]
        if sub.empty:
            continue
        mu = [float(sub[f"dpearson_r{int(r * 100)}"].mean()) for r in RATIOS]
        sd = [float(sub[f"dpearson_r{int(r * 100)}"].std(ddof=1)) for r in RATIOS]
        style = ST.series_style(k)
        axes[0].errorbar(RATIOS, mu, yerr=sd, capsize=2.0, linewidth=ST.LINE_WIDTH,
                         **style)
        handle.append(ST.proxy(style["color"], style["linestyle"], style["marker"],
                               GROUP_LABEL[g]))
    axes[0].set_xlabel("缺失率 r")
    axes[0].set_ylabel("ΔPearson（相对完整输入）")
    axes[0].set_xticks(list(RATIOS))
    axes[0].set_xticklabels([f"{int(r * 100)}%" for r in RATIOS])
    ST.panel_label(axes[0], "(a) 缺失敏感度")
    ST.corner_note(axes[0], "T/TA/TV/TAV 均值")
    ST.style_axes(axes[0])

    # ---- (b) 模块贡献两口径对照
    labels = ["缺失\n嵌入 E", "掩码\n训练 C", "动态\n门控 G", "C×G\n完整", "C|G\n缺失增强"]
    conds = (("complete", "完整输入", ST.COLOR["faint"]),
             (f"T_r{int(HEAD_RATIO * 100)}_random", "文本缺失 70%", ST.COLOR["text"]))
    width = 0.34
    x = np.arange(len(CONTRASTS))
    for k, (cond, cname, color) in enumerate(conds):
        vals, errs = [], []
        for name, _, _ in CONTRASTS:
            cell = contrib[(contrib["contrast"] == name) & (contrib["metric"] == "pearson")
                           & (contrib["condition"] == cond)]
            if cell.empty:
                vals.append(np.nan)
                errs.append(0.0)
                continue
            v = float(cell["delta_mean"].iloc[0])
            vals.append(v)
            errs.append((float(cell["ci_high"].iloc[0]) - float(cell["ci_low"].iloc[0])) / 2)
        axes[1].bar(x + (k - 0.5) * width, vals, width, yerr=errs, capsize=2.0,
                    color=color, edgecolor=ST.FRAME_COLOR, linewidth=0.5,
                    error_kw={"elinewidth": 0.7, "ecolor": ST.FRAME_COLOR},
                    label=cname)
    axes[1].axhline(0, color=ST.COLOR["ink"], linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Δ 相关系数（对参照臂）")
    ST.panel_label(axes[1], "(b) 模块贡献 ±95% CI")
    ST.style_axes(axes[1])
    handle.append(ST.proxy(ST.COLOR["faint"], label="完整输入"))
    handle.append(ST.proxy(ST.COLOR["text"], label="文本缺失 70%"))
    fig.tight_layout()
    ST.legend_below(fig, handle, [h.get_label() for h in handle], ncol=3)
    ST.save_png(fig, out)


def plot_absolute_pearson(sens: pd.DataFrame, arms: Sequence[str], labels: Sequence[str],
                          note: str, out: Path, ncol: int = 2) -> None:
    """通用：若干臂的**绝对 Pearson** 随缺失率曲线（3 种子均值 ± 种子间 sd）。

    用绝对量而非 Δ：Δ 图会让"对自身训练分布不敏感"的臂显得鲁棒（假象），
    绝对量才能暴露其完整输入性能本身已塌。
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=ST.strip(1, aspect=1.35))
    xs = [0.0] + list(RATIOS)
    handle = []
    for k, g in enumerate(arms):
        sub = sens[sens["group"] == g]
        if sub.empty:
            continue
        base = sub["complete_pearson"].to_numpy(dtype=float)
        mu, sd = [], []
        for r in xs:
            v = base if r == 0 else base - sub[f"dpearson_r{int(r * 100)}"].to_numpy(dtype=float)
            mu.append(float(np.mean(v)))
            sd.append(float(np.std(v, ddof=1)))
        style = ST.series_style(k)
        ax.errorbar(xs, mu, yerr=sd, capsize=2.0, linewidth=ST.LINE_WIDTH, **style)
        handle.append(ST.proxy(style["color"], style["linestyle"], style["marker"],
                               labels[k]))
    ax.set_xlabel("缺失率 r（含文本缺失的 4 个非退化组合均值）")
    ax.set_ylabel("验证集 Pearson")
    ax.set_xticks(xs)
    ax.set_xticklabels(["完整"] + [f"{int(r * 100)}%" for r in RATIOS])
    ST.panel_label(ax, note)
    ST.style_axes(ax)
    fig.tight_layout()
    ST.legend_below(fig, handle, [h.get_label() for h in handle], ncol=ncol)
    ST.save_png(fig, out)


def fig_imputation(sens: pd.DataFrame, out: Path) -> None:
    """缺失感知主干（G4）与三条补全基线的绝对 Pearson 对照。"""
    arms: Tuple[str, ...] = ("G4",) + IMPUTE_GROUPS
    labels = [GROUP_LABEL.get(g) or IMPUTE_LABEL.get(g, g) for g in arms]
    plot_absolute_pearson(sens, arms, labels, "(a) 缺失感知 vs 补全基线", out)


def fig_capacity(sens: pd.DataFrame, out: Path) -> None:
    """三个容量档位的绝对 Pearson 对照（现役 128×1 层 vs 降档 vs 升档）。"""
    labels = [CAP_LABEL.get(g, g) for g in CAP_GROUPS]
    plot_absolute_pearson(sens, CAP_GROUPS, labels, "(a) 容量档位对比", out, ncol=1)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    (C.TABLE_DIR).mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    if not runs:
        logger.error("未找到 t28 产物（%s）；先跑 code/q2/t28_module_ablation_seeds.py", SEED_DIR)
        return 1
    logger.info("装载：%s", {g: sorted(s) for g, s in runs.items()})

    rng = np.random.default_rng(SEED)
    agg = scenario_table(runs)
    agg.to_csv(C.TABLE_DIR / "t29_scenario_seeds.csv", index=False, encoding="utf-8-sig")

    sens = sensitivity_table(runs)
    sens.to_csv(C.TABLE_DIR / "t29_module_sensitivity.csv", index=False, encoding="utf-8-sig")

    rows: List[Dict[str, Any]] = []
    conds = ["complete"] + [f"T_r{int(r * 100)}_random" for r in RATIOS]
    for name, arm, ref in CONTRASTS + IMPUTE_CONTRASTS + CAP_CONTRASTS:
        for metric in METRICS:
            for cond in conds:
                res = paired_bootstrap(runs, arm, ref, cond, metric, rng)
                if not res.get("n_seeds"):
                    continue
                rows.append({"contrast": name, "contrast_cn": CONTRAST_CN[name],
                             "arm": arm, "ref": ref, "metric": metric,
                             "condition": cond, **res})
    contrib = pd.DataFrame(rows)
    contrib.to_csv(C.TABLE_DIR / "t29_module_contrib_conditions.csv",
                   index=False, encoding="utf-8-sig")

    # 判赢：完整输入 Corr vs 文本缺失 70% 的 ΔCorr（模块 + 补全基线 + 容量档位对照）
    win: List[Dict[str, Any]] = []
    for name, _, _ in CONTRASTS + IMPUTE_CONTRASTS + CAP_CONTRASTS:
        c_full = contrib[(contrib.contrast == name) & (contrib.metric == "pearson")
                         & (contrib.condition == "complete")]
        cond70 = contrib[(contrib.contrast == name) & (contrib.metric == "pearson")
                         & (contrib.condition == f"T_r{int(HEAD_RATIO * 100)}_random")]
        if c_full.empty or cond70.empty:
            continue
        f, h = c_full.iloc[0], cond70.iloc[0]
        n_seeds = int(min(f["n_seeds"], h["n_seeds"]))
        se = max(float(f["delta_seed_sd"]), 1e-9)
        decisive = n_seeds >= 2      # 单种子无种子维方差可言，判赢栏置空
        win.append({
            "contrast": name, "contrast_cn": CONTRAST_CN[name], "n_seeds": n_seeds,
            "full_delta": f["delta_mean"], "full_ci": [f["ci_low"], f["ci_high"]],
            "full_sig": bool(f["ci_low"] > 0 or f["ci_high"] < 0),
            "r70_delta": h["delta_mean"], "r70_ci": [h["ci_low"], h["ci_high"]],
            "r70_sig": bool(h["ci_low"] > 0 or h["ci_high"] < 0),
            "seed_sd": f["delta_seed_sd"],
            "win_full": bool(decisive and abs(f["delta_mean"]) >= WIN_FACTOR * se),
            "win_r70": bool(decisive and abs(h["delta_mean"]) >= WIN_FACTOR * se),
        })
    win_df = pd.DataFrame(win)
    win_df.to_csv(C.TABLE_DIR / "t29_winning_criteria.csv", index=False, encoding="utf-8-sig")
    logger.info("判赢表：\n%s", win_df.to_string(index=False))

    fig_module_ablation(sens, contrib, C.FIG_DIR / "fig_q2_module_ablation.png")
    fig_imputation(sens, C.FIG_DIR / "fig_q2_imputation_baseline.png")
    fig_capacity(sens, C.FIG_DIR / "fig_q2_capacity.png")

    (C.OUT_DIR / "t29_module_ablation_stats.json").write_text(json.dumps({
        "n_seeds": {g: len(s) for g, s in runs.items()},
        "non_degenerate_combos": list(NON_DEGENERATE),
        "ratios": list(RATIOS),
        "n_boot": N_BOOT,
        "winning_criteria": win,
        "headline_r70": win_df.to_dict("records") if not win_df.empty else [],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("汇总 → %s", C.OUT_DIR / "t29_module_ablation_stats.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
