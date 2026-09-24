"""Q1 素材包制作：打包给论文撰写用的成品材料（默认不含大特征文件）。

用法：
  python t11_pack_handoff.py --dry-run        # 只看清单
  python t11_pack_handoff.py                  # → output/q1/handoff/q1_handoff.zip（约 1 MB）
  python t11_pack_handoff.py --with-features  # 附 q1_features.npz（约 8 MB）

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
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t11_pack")

ZIP_ROOT = "q1_handoff"
REPORT_DIR = Path(C.ROOT) / "reports"


def collect(with_features: bool) -> List[Tuple[Path, str]]:
    """返回 [(源文件, 包内路径)]。"""
    items: List[Tuple[Path, str]] = [
        (REPORT_DIR / "Q1_HANDOFF_GUIDE.md", f"{ZIP_ROOT}/00_导读与写作指引.md"),
        (REPORT_DIR / "ANALYSIS_MODELING_REPORT.md", f"{ZIP_ROOT}/ANALYSIS_MODELING_REPORT.md"),
        (REPORT_DIR / "CODE_OUTPUTS_MANIFEST.md", f"{ZIP_ROOT}/CODE_OUTPUTS_MANIFEST.md"),
        (C.OUT_DIR / "README_reproduce.md", f"{ZIP_ROOT}/README_reproduce.md"),
    ]
    for name in ("manifest.csv", "q1_summary_100.csv", "q1_summary_wide.csv"):
        items.append((C.OUT_DIR / name, f"{ZIP_ROOT}/{name}"))
    for p in sorted(C.TABLE_DIR.glob("*.csv")):
        items.append((p, f"{ZIP_ROOT}/tables/{p.name}"))
    for p in sorted(C.FIG_DIR.glob("*.png")):
        items.append((p, f"{ZIP_ROOT}/figures/{p.name}"))
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        items.append((p, f"{ZIP_ROOT}/code/{p.name}"))
    # 出图样式模块（t8_summary 依赖；缺了队友无法重绘对齐图）
    items.append((Path(__file__).resolve().parent.parent / "academic_style.py",
                  f"{ZIP_ROOT}/code/academic_style.py"))
    if with_features:
        npz = C.FEAT_DIR / "q1_features.npz"
        items.append((npz, f"{ZIP_ROOT}/features/{npz.name}"))
    return items


def main() -> int:
    ap = argparse.ArgumentParser(description="制作 Q1 论文撰写素材包")
    ap.add_argument("--with-features", action="store_true", help="附 q1_features.npz（+6.8 MB）")
    ap.add_argument("--out", default=None, help="输出 zip 路径（默认 output/q1/handoff/q1_handoff.zip）")
    ap.add_argument("--dry-run", action="store_true", help="只列出清单，不打包")
    args = ap.parse_args()

    out = Path(args.out) if args.out else C.OUT_DIR / "handoff" / "q1_handoff.zip"
    items = collect(args.with_features)
    missing = [str(src) for src, _ in items if not src.is_file()]
    if missing:
        logger.error("缺失 %d 个文件，无法打包：", len(missing))
        for m in missing[:5]:
            logger.error("  - %s", m)
        return 1

    total = sum(src.stat().st_size for src, _ in items)
    logger.info("打包 %d 个文件，原始 %.2f MB（含特征文件: %s）",
                len(items), total / 1048576, args.with_features)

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
    logger.info("直接把这个 zip 发给队友即可（微信/QQ/网盘），解压后先读 00_导读与写作指引.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
