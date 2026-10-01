"""Q2 素材包制作：打包给论文撰写用的成品材料（不含模型权重与原始数据）。

用法：
  python t16_pack_handoff.py --dry-run        # 只看清单
  python t16_pack_handoff.py                  # → output/q2/handoff/q2_handoff.zip（约 1~2 MB）

包内结构：
  q2_handoff/00_导读与写作指引.md      队友先读这个
  q2_handoff/{TECHNICAL_REPORT,Q2_V2_RESULTS,LITERATURE_BENCHMARK_SURVEY}.md
  q2_handoff/metrics/*.json            各实验指标（含 ★ 最终推荐口径 t18_super_ensemble_metrics）
  q2_handoff/tables/*.csv              全部结果表
  q2_handoff/figures/*.png             论文配图（300dpi PNG，样式见 code/academic_style.py）
  q2_handoff/predictions/*.csv         附件3 预测（含 ★ 最终推荐 t18_final_a3_predictions）
  q2_handoff/t8_cloud/**               云端 t8 正式结果（6 种子 / 消融 / 超参搜索）
  q2_handoff/code/{q2,cloud}/**        实现脚本与云端运维脚本（后者取自 code/_archive/cloud/）
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import zipfile
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t16_pack")

ZIP_ROOT = "q2_handoff"
REPORT_DIR = Path(C.ROOT) / "reports"
CODE_Q2_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_Q2_DIR.parent
CODE_CLOUD_DIR = CODE_ROOT / "_archive" / "cloud"   # 云端运维脚本归档位置

# (reports 下文件名, 包内路径)
REPORT_FILES: Tuple[Tuple[str, str], ...] = (
    ("Q2_HANDOFF_GUIDE.md", f"{ZIP_ROOT}/00_导读与写作指引.md"),
    ("HANDOFF_FULL_20260925.md", f"{ZIP_ROOT}/01_更新说明_20260925.md"),
    ("TECHNICAL_REPORT.md", f"{ZIP_ROOT}/TECHNICAL_REPORT.md"),
    ("Q2_V2_RESULTS.md", f"{ZIP_ROOT}/Q2_V2_RESULTS.md"),
    ("LITERATURE_BENCHMARK_SURVEY.md", f"{ZIP_ROOT}/LITERATURE_BENCHMARK_SURVEY.md"),
    ("CODE_OUTPUTS_MANIFEST.md", f"{ZIP_ROOT}/CODE_OUTPUTS_MANIFEST.md"),
)

# (Q2 产出目录下文件名, 包内相对路径)
# ★ 标记的是"最终推荐口径 + 题面明文要求"的成果，缺了论文无法直接引用
METRIC_FILES: Tuple[Tuple[str, str], ...] = (
    ("full_metrics.json", "metrics/full_metrics.json"),
    ("t18_super_ensemble_metrics.json", "metrics/t18_super_ensemble_metrics.json"),   # ★ 最终推荐口径
    ("t23_degradation_summary.json", "metrics/t23_degradation_summary.json"),         # ★ 题面 3.(2)
    ("t24_error_attribution.json", "metrics/t24_error_attribution.json"),             # ★ 题面 3.(4)
    ("t7_finetune_text_metrics.json", "metrics/t7_finetune_text_metrics.json"),
    ("t10_baselines_metrics.json", "metrics/t10_baselines_metrics.json"),
    ("t11_module_ablation_metrics.json", "metrics/t11_module_ablation_metrics.json"),
    ("t13_m3s_metrics.json", "metrics/t13_m3s_metrics.json"),
    ("t14_ensemble_metrics_mtt.json", "metrics/t14_ensemble_metrics_mtt.json"),
    ("t14_ensemble_metrics_all4.json", "metrics/t14_ensemble_metrics_all4.json"),
    ("t14_ensemble_metrics.json", "metrics/t14_ensemble_metrics.json"),
    ("t15_m3s_seed_stats.json", "metrics/t15_m3s_seed_stats.json"),
    ("t18_tta_metrics.json", "metrics/t18_tta_metrics.json"),
    ("t19_threshold_calib.json", "metrics/t19_threshold_calib.json"),
    ("t20_datastructure.json", "metrics/t20_datastructure.json"),
    ("t27_cls_ensemble.json", "metrics/t27_cls_ensemble.json"),
    ("t29_module_ablation_stats.json", "metrics/t29_module_ablation_stats.json"),   # ★ 模块贡献多种子检验
    ("q2_predictions.csv", "predictions/q2_predictions.csv"),
    ("t18_final_a3_predictions.csv", "predictions/t18_final_a3_predictions.csv"),     # ★ 最终提交文件
)

# 2026-09-25 增补：逐 run 逐样本预测目录（npz/csv/json，不含模型权重）
RUN_DIRS: Tuple[Tuple[str, str], ...] = (
    ("t28_module_seeds", "runs/module_ablation"),
    ("t30_imputation", "runs/imputation"),
    ("t31_capacity", "runs/capacity"),
)

# 附件3 的 t8 微调档预测：由云端产物目录取用，单独入 predictions/
MMFT_PRED_REL = "cloud/final/q2/q2_predictions_mmft.csv"

# 云端 t8 结果抓取规则（相对 output/q2/cloud 的 glob，包内前缀 t8_cloud/，保留原相对层级）
CLOUD_PATTERNS: Tuple[str, ...] = (
    "*.csv",
    "*.json",
    "final/q2/*.json",
    "seeds_metrics/*/*.json",
    "m3s_seeds/*/*.json",
    "m3s_seeds/*/*.csv",
    "final_artifacts/output/tune/*/*.json",
)


def collect() -> List[Tuple[Path, str]]:
    """汇总 (源文件, 包内路径)，保持章节顺序。"""
    items: List[Tuple[Path, str]] = []
    for name, arc in REPORT_FILES:
        items.append((REPORT_DIR / name, arc))
    for name, rel in METRIC_FILES:
        items.append((C.OUT_DIR / name, f"{ZIP_ROOT}/{rel}"))
    items.append((C.OUT_DIR / MMFT_PRED_REL, f"{ZIP_ROOT}/predictions/q2_predictions_mmft.csv"))
    for p in sorted(C.TABLE_DIR.glob("*")):
        if p.is_file():
            items.append((p, f"{ZIP_ROOT}/tables/{p.name}"))
    for p in sorted(C.FIG_DIR.glob("*.png")):
        items.append((p, f"{ZIP_ROOT}/figures/{p.name}"))
    for src_dir, arc_dir in RUN_DIRS:
        run_root = C.OUT_DIR / src_dir
        for p in sorted(run_root.glob("*")):
            if p.is_file() and p.suffix != ".pt":
                items.append((p, f"{ZIP_ROOT}/{arc_dir}/{p.name}"))
    items.extend(_collect_cloud())
    for p in sorted(CODE_Q2_DIR.glob("*.py")):
        items.append((p, f"{ZIP_ROOT}/code/q2/{p.name}"))
    # 出图样式模块（t4/t23/t24/t25 依赖；缺了队友无法重绘配图）
    items.append((CODE_ROOT / "academic_style.py", f"{ZIP_ROOT}/code/academic_style.py"))
    # 云端运维脚本已归入代码归档目录，包内保留 code/cloud/ 层级便于阅读
    for p in sorted(list(CODE_CLOUD_DIR.glob("*.py")) + list(CODE_CLOUD_DIR.glob("*.sh"))):
        items.append((p, f"{ZIP_ROOT}/code/cloud/{p.name}"))
    return items


def _collect_cloud() -> List[Tuple[Path, str]]:
    """收集云端 t8 的 json/csv 结果，包内保留下载时的相对目录层级。"""
    cloud = C.OUT_DIR / "cloud"
    items: List[Tuple[Path, str]] = []
    for pattern in CLOUD_PATTERNS:
        for p in sorted(cloud.glob(pattern)):
            if not p.is_file():
                continue
            rel = p.relative_to(cloud).as_posix()
            items.append((p, f"{ZIP_ROOT}/t8_cloud/{rel}"))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="制作 Q2 论文撰写素材包")
    ap.add_argument("--out", default=None, help="输出 zip 路径（默认 output/q2/handoff/q2_handoff.zip）")
    ap.add_argument("--dry-run", action="store_true", help="只列出清单，不打包")
    args = ap.parse_args()

    out = Path(args.out) if args.out else C.OUT_DIR / "handoff" / "q2_handoff.zip"
    items = collect()

    missing = [str(src) for src, _ in items if not src.is_file()]
    if missing:
        logger.error("缺失 %d 个文件，无法打包：", len(missing))
        for m in missing[:10]:
            logger.error("  - %s", m)
        return 1

    total = sum(src.stat().st_size for src, _ in items)
    logger.info("打包 %d 个文件，原始 %.2f MB", len(items), total / 1048576)

    if args.dry_run:
        for src, arc in items:
            logger.info("  %8.1f KB  %s", src.stat().st_size / 1024, arc)
        logger.info("合计 %.2f MB（dry-run，未打包）", total / 1048576)
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in items:
            zf.write(src, arc)
    logger.info("完成 → %s（%.2f MB，用时 %.1fs）", out, out.stat().st_size / 1048576,
                time.time() - t0)
    logger.info("直接把这个 zip 发给队友即可，解压后先读 00_导读与写作指引.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
