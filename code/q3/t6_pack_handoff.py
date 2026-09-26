"""Q3 素材包制作：打包给论文撰写用的成品材料（默认不含模型权重）。

用法：
  python t6_pack_handoff.py --dry-run        # 只看清单
  python t6_pack_handoff.py                  # → output/q3/handoff/q3_handoff.zip（约 4 MB）
  python t6_pack_handoff.py --with-models    # 附 mat_q3_noaug*.pt（+16.5 MB）

包内结构：
  q3_handoff/00_导读与写作指引.md        队友先读这个
  q3_handoff/{TECHNICAL_REPORT,CODE_OUTPUTS_MANIFEST}.md
  q3_handoff/predictions/*.csv            附件4 预测与解释卡（含词级证据版）
  q3_handoff/metrics/*.json               全部汇总指标
  q3_handoff/tables/*.csv                 支撑表（留一扰动明细、稳定性）
  q3_handoff/figures/*.png                论文配图（300dpi PNG）
  q3_handoff/keyframes/*.jpg              视觉关键帧（57 张）
  q3_handoff/code/q3/*.py                 实现脚本（含出图样式模块）
  q3_handoff/code/{academic_style,t26_pred_distribution_figure}.py  样式模块与跨问展示图脚本

产物用 zip 打包（非 ASCII 文件名自动带 UTF-8 标记），队友解压即可。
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_pack")

ZIP_ROOT = "q3_handoff"
REPORT_DIR = Path(C.ROOT) / "reports"
CODE_Q3_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_Q3_DIR.parent

# (reports 下文件名, 包内路径)
REPORT_FILES: Tuple[Tuple[str, str], ...] = (
    ("Q3_HANDOFF_GUIDE.md", f"{ZIP_ROOT}/00_导读与写作指引.md"),
    ("HANDOFF_FULL_20260925.md", f"{ZIP_ROOT}/01_更新说明_20260925.md"),
    ("TECHNICAL_REPORT.md", f"{ZIP_ROOT}/TECHNICAL_REPORT.md"),
    ("CODE_OUTPUTS_MANIFEST.md", f"{ZIP_ROOT}/CODE_OUTPUTS_MANIFEST.md"),
)

# (output/q3 下文件名, 包内相对路径)
PRED_FILES: Tuple[Tuple[str, str], ...] = (
    ("q3_predictions_explanations.csv", "predictions/q3_predictions_explanations.csv"),
    ("q3_predictions_explanations_wordlevel.csv",
     "predictions/q3_predictions_explanations_wordlevel.csv"),
)

METRIC_FILES: Tuple[Tuple[str, str], ...] = (
    ("q3_explain_summary.json", "metrics/q3_explain_summary.json"),
    ("q3_noaug_metrics.json", "metrics/q3_noaug_metrics.json"),
    ("q3_noaug_metrics_s43.json", "metrics/q3_noaug_metrics_s43.json"),
    ("q3_noaug_metrics_s44.json", "metrics/q3_noaug_metrics_s44.json"),
    ("q3_perturbation_summary.json", "metrics/q3_perturbation_summary.json"),
    ("q3_word_level_summary.json", "metrics/q3_word_level_summary.json"),
    ("q3_explain_stability.json", "metrics/q3_explain_stability.json"),
    ("q3_error_attribution.json", "metrics/q3_error_attribution.json"),
    ("t10_summary.json", "metrics/t10_summary.json"),            # ★ 分极性 + 判别力（2026-09-25）
    ("t11_pos_summary.json", "metrics/t11_pos_summary.json"),    # ★ 词性统计（2026-09-25）
    ("t12_semantics_summary.json", "metrics/t12_semantics_summary.json"),  # ★ 语义描述（2026-09-25）
)

MODEL_FILES: Tuple[str, ...] = ("mat_q3_noaug.pt", "mat_q3_noaug_s43.pt", "mat_q3_noaug_s44.pt")


def collect(with_models: bool) -> List[Tuple[Path, str]]:
    """返回 [(源文件, 包内路径)]，顺序即章节顺序。"""
    items: List[Tuple[Path, str]] = []
    for name, arc in REPORT_FILES:
        items.append((REPORT_DIR / name, arc))
    for name, rel in PRED_FILES:
        items.append((C.Q3_OUT_DIR / name, f"{ZIP_ROOT}/{rel}"))
    for name, rel in METRIC_FILES:
        items.append((C.Q3_OUT_DIR / name, f"{ZIP_ROOT}/{rel}"))
    for p in sorted((C.Q3_OUT_DIR / "tables").glob("*")):
        if p.is_file():
            items.append((p, f"{ZIP_ROOT}/tables/{p.name}"))
    for p in sorted(C.Q3_FIG_DIR.glob("*.png")):
        items.append((p, f"{ZIP_ROOT}/figures/{p.name}"))
    for p in sorted(C.Q3_FRAME_DIR.glob("*.jpg")):
        items.append((p, f"{ZIP_ROOT}/keyframes/{p.name}"))
    for p in sorted(CODE_Q3_DIR.glob("*.py")):
        items.append((p, f"{ZIP_ROOT}/code/q3/{p.name}"))
    items.append((CODE_ROOT / "academic_style.py", f"{ZIP_ROOT}/code/academic_style.py"))
    # 附件4 预测分布图的产出脚本在 code/ 根目录（跨问脚本），需一并收录才可复现
    items.append((CODE_ROOT / "t26_pred_distribution_figure.py",
                  f"{ZIP_ROOT}/code/t26_pred_distribution_figure.py"))
    if with_models:
        for name in MODEL_FILES:
            items.append((C.Q3_OUT_DIR / name, f"{ZIP_ROOT}/models/{name}"))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="制作 Q3 论文撰写素材包")
    ap.add_argument("--with-models", action="store_true", help="附 3 个 .pt 模型权重（+16.5 MB）")
    ap.add_argument("--out", default=None, help="输出 zip 路径（默认 output/q3/handoff/q3_handoff.zip）")
    ap.add_argument("--dry-run", action="store_true", help="只列出清单，不打包")
    args = ap.parse_args()

    out = Path(args.out) if args.out else C.Q3_OUT_DIR / "handoff" / "q3_handoff.zip"
    items = collect(args.with_models)
    missing = [str(src) for src, _ in items if not src.is_file()]
    if missing:
        logger.error("缺失 %d 个文件，无法打包：", len(missing))
        for m in missing[:8]:
            logger.error("  - %s", m)
        return 1

    total = sum(src.stat().st_size for src, _ in items)
    logger.info("打包 %d 个文件，原始 %.2f MB（含模型权重: %s）",
                len(items), total / 1048576, args.with_models)

    if args.dry_run:
        for src, arc in items:
            logger.info("  %9.1f KB  %s", src.stat().st_size / 1024, arc)
        logger.info("合计 %.2f MB（dry-run，未打包）", total / 1048576)
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in items:
            zf.write(src, arc)
    logger.info("完成 → %s（%.2f MB，用时 %.1fs）", out, out.stat().st_size / 1048576,
                time.time() - t0)
    logger.info("直接把这个 zip 发给队友即可（微信/QQ/网盘），解压后先读 00_导读与写作指引.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
