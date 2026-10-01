"""Q2-T10 传统机器学习基线（下限基准）：随机森林 / XGBoost / LightGBM。

定位：证明"时序融合模型优于传统方法"。三者都是**样本级**模型，
必须先把 50 步时序压成样本级向量 —— 这一步本身就丢弃了时序动态，
正是它们作为下限的原因，论文中须显式点明（而非只报一个低分）。

口径（与深度模型严格对齐，保证可比）：
  - 池化：**掩码均值池化**（复用 `t6_analysis.pooled_mean`）。
    不可用朴素全局平均：附件2 中 audio/vision 全零行占 54.7% / 57.2%
    （静音段、无脸段的自然输出），朴素平均会把缺失位的零值混入，
    凭空稀释特征、拉低基线，使"时序模型更优"的对比失真。
  - 特征：三模态拼接 768 + 74 + 35 = 877 维
  - 划分：附件2 train 3395 / valid 728，与 MAT 完全相同
  - 指标：复用 `t3_smoke.compute_metrics`（Acc / 宏F1 / MAE / Pearson）
  - 评估：完整输入 + 与 MAT 同种子、同注入函数的 4 个受控场景（`config.SCENARIOS`）

产出：output/q2/t10_baselines_metrics.json、tables/t10_baselines_scenarios.csv
运行：python code/q2/t10_baselines.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
import t3_smoke as S  # noqa: E402
import t5_full as F  # noqa: E402
import t6_analysis as A  # noqa: E402  （复用掩码均值池化，与线性探针同口径）
from t0_data import a2_split_to_arrays, load_a2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t10_baselines")

MODEL_NAMES: Tuple[str, ...] = ("rf", "xgb", "lgbm")


def build_features(arrays: Dict[str, np.ndarray],
                   masks: Dict[str, np.ndarray]) -> np.ndarray:
    """三模态掩码均值池化后拼接 → (N, 768+74+35)。

    池化丢弃时序动态，这正是本基线组作为"下限"的根据。
    """
    return np.concatenate([A.pooled_mean(arrays[m], masks[m]) for m in C.MODALITIES], axis=1)


def make_pair(name: str) -> Tuple[Any, Any]:
    """按名称构造（分类器, 回归器）对；超参取自 config，不做精细调参。"""
    seed = C.SEED
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        kw = {"n_estimators": C.TREE_N_ESTIMATORS, "n_jobs": -1, "random_state": seed}
        return RandomForestClassifier(**kw), RandomForestRegressor(**kw)
    if name == "xgb":
        from xgboost import XGBClassifier, XGBRegressor
        kw = {"n_estimators": C.TREE_N_ESTIMATORS, "max_depth": C.TREE_MAX_DEPTH,
              "learning_rate": C.TREE_LEARNING_RATE, "tree_method": "hist",
              "random_state": seed, "verbosity": 0}
        return XGBClassifier(**kw), XGBRegressor(**kw)
    if name == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        kw = {"n_estimators": C.TREE_N_ESTIMATORS, "learning_rate": C.TREE_LEARNING_RATE,
              "random_state": seed, "verbose": -1}
        return LGBMClassifier(**kw), LGBMRegressor(**kw)
    raise ValueError(f"未知模型名：{name}")


def predict_pair(clf: Any, reg: Any, x: np.ndarray,
                 va: Dict[str, np.ndarray]) -> Dict[str, float]:
    """在给定特征上评估一对模型（指标口径与深度模型完全一致）。"""
    cls_pred = np.asarray(clf.predict(x), dtype=np.int64)
    reg_pred = np.asarray(reg.predict(x), dtype=np.float32)
    return S.compute_metrics(reg_pred, cls_pred, va["reg"], va["cls"])


def scenario_view(va: Dict[str, np.ndarray], frac: float, mods: Tuple[int, ...],
                  span: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """按场景做受控注入，返回 (特征数组, 掩码) 副本。

    与 `t5_full.eval_injected` 同种子、同注入函数，故各场景与已发布的消融矩阵逐条件可比。
    """
    rng = np.random.default_rng(C.SEED + C.SCENARIO_SEED_OFFSET)
    arrays = {"text": va["text"], "audio": va["audio"].copy(), "vision": va["vision"].copy()}
    masks = {m: va["masks"][m].copy() for m in C.MODALITIES}
    if frac > 0:
        for j in range(arrays["audio"].shape[0]):
            M.inject_fraction(arrays["audio"][j], arrays["vision"][j],
                              {m: masks[m][j] for m in C.MODALITIES}, rng, frac, mods, span=span)
    return arrays, masks


def modality_label(mods: Tuple[int, ...]) -> str:
    """模态索引组 → 可读标签。"""
    return "+".join(C.MODALITIES[i] for i in mods) if mods else "-"


def main() -> int:
    t_start = time.time()
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    S.set_seed(C.SEED)

    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    F.build_masks(tr)
    F.build_masks(va)

    xtr = build_features(tr, tr["masks"])
    logger.info("训练特征 %s（三模态掩码均值池化拼接，%d 维）；train=%d valid=%d",
                xtr.shape, xtr.shape[1], xtr.shape[0], va["cls"].shape[0])

    records: List[Dict[str, Any]] = []
    fit_seconds: Dict[str, float] = {}
    for name in MODEL_NAMES:
        clf, reg = make_pair(name)
        t0 = time.time()
        clf.fit(xtr, tr["cls"])
        reg.fit(xtr, tr["reg"])
        fit_seconds[name] = round(time.time() - t0, 1)
        logger.info("[%s] 训练完成（%.1fs）", name, fit_seconds[name])
        for sname, frac, mods, span in C.SCENARIOS:
            arrays, masks = scenario_view(va, frac, mods, span)
            met = predict_pair(clf, reg, build_features(arrays, masks), va)
            records.append({"model": name, "scenario": sname, "missing_frac": frac,
                            "modalities": modality_label(mods), "span": span, **met})
            logger.info("[%-4s / %-13s] acc=%.4f 宏F1=%.4f mae=%.4f pearson=%.4f",
                        name, sname, met["acc"], met["f1_macro"], met["mae"], met["pearson"])

    pd.DataFrame(records).to_csv(C.T10_SCENARIO_CSV, index=False, encoding="utf-8-sig")

    maj = int(np.bincount(tr["cls"], minlength=C.N_CLASSES).argmax())
    out: Dict[str, Any] = {
        "budget": "traditional_baselines",
        "device": C.DEVICE,
        "feature_dim": int(xtr.shape[1]),
        "train": int(xtr.shape[0]), "valid": int(va["cls"].shape[0]),
        "models": list(MODEL_NAMES),
        "fit_seconds": fit_seconds,
        "pooling": "masked_mean（掩码均值池化，丢弃时序动态）",
        "trivial_baseline": {
            "majority_class": C.CLASS_NAMES[maj],
            "acc": float((va["cls"] == maj).mean()),
            "mae_mean_pred": float(np.abs(va["reg"] - tr["reg"].mean()).mean()),
        },
        "metrics": records,
        "total_seconds": round(time.time() - t_start, 1),
    }
    C.T10_METRICS.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                             encoding="utf-8")
    logger.info("平凡基线（对照）: 多数类 Acc=%.4f / 均值回归 MAE=%.4f",
                out["trivial_baseline"]["acc"], out["trivial_baseline"]["mae_mean_pred"])
    logger.info("全部完成，总耗时 %.1fs；产出 → %s / %s",
                out["total_seconds"], C.T10_METRICS.name, C.T10_SCENARIO_CSV.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
