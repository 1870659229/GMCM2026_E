"""Q2-T0 前置探测：确认附件2/3/4 pkl 的真实字段结构与形状。

用途：为 Dataset 实现提供准确口径（不猜测、不假设）。
输出：控制台结构化打印 + output/q2/tables/t0_probe.txt
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, TextIO

import numpy as np

ROOT = Path(r"d:/py_project/GMCM2026_E")
A2 = ROOT / "E题" / "E题数据" / "附件2-数据集特征文件"
A3 = ROOT / "E题" / "E题数据" / "附件3-模态缺失特征样本"
A4 = ROOT / "E题" / "E题数据" / "附件4-可解释专项视频样本与特征文件" / "附件4-可解释专项视频样本与特征文件"
OUT = ROOT / "output" / "q2" / "tables" / "t0_probe.txt"


def describe(name: str, obj: Any, fh: TextIO, depth: int = 0, max_items: int = 3) -> None:
    """递归打印对象类型/形状/样本值摘要。"""
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict({len(obj)} keys)", file=fh)
        for k in list(obj.keys())[:40]:
            describe(str(k), obj[k], fh, depth + 1, max_items)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__}(len={len(obj)})", file=fh)
        head = obj[:1] if len(obj) > 1 else obj
        for i, v in enumerate(head):
            describe(f"[{i}]", v, fh, depth + 1, max_items)
    elif isinstance(obj, np.ndarray):
        info = f"{pad}{name}: ndarray shape={obj.shape} dtype={obj.dtype}"
        if obj.size and obj.dtype.kind in "fiu":
            flat = obj.reshape(-1)
            info += f" min={flat.min():.4g} max={flat.max():.4g} mean={flat.mean():.4g}"
            if obj.ndim >= 2 and obj.shape[0] > 1:
                row0 = obj[0].reshape(-1)
                info += f" row0_nonzero={int(np.count_nonzero(row0))}/{row0.size}"
        print(info, file=fh)
    elif isinstance(obj, str):
        s = obj if len(obj) <= 60 else obj[:57] + "..."
        print(f"{pad}{name}: str = {s!r}", file=fh)
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {obj!r}", file=fh)


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        print("PyTorch/NumPy 可用性检查", file=fh)
        import torch  # noqa: F401  # 确认环境

        print(f"torch = {torch.__version__}, numpy = {np.__version__}", file=fh)

        print("\n===== 附件2 aligned_50.pkl =====", file=fh)
        a2 = pickle.load((A2 / "aligned_50.pkl").open("rb"))
        describe("a2", a2, fh)

        print("\n===== 附件2 unaligned_50.pkl =====", file=fh)
        a2u = pickle.load((A2 / "unaligned_50.pkl").open("rb"))
        describe("a2u", a2u, fh)

        print("\n===== 附件3 对齐版 01 =====", file=fh)
        a3 = pickle.load((A3 / "对齐版本" / "附件3_01.pkl").open("rb"))
        describe("a3_01", a3, fh)

        print("\n===== 附件3 未对齐版 01 =====", file=fh)
        a3u = pickle.load((A3 / "未对齐版本" / "附件3_未对齐版本_01.pkl").open("rb"))
        describe("a3u_01", a3u, fh)

        print("\n===== 附件4 对齐版 01 =====", file=fh)
        a4 = pickle.load((A4 / "对齐版本" / "01.pkl").open("rb"))
        describe("a4_01", a4, fh)

        print("\n===== 附件4 未对齐版 01 =====", file=fh)
        a4u = pickle.load((A4 / "未对齐版本" / "01.pkl").open("rb"))
        describe("a4u_01", a4u, fh)
    print(f"探测结果已写入 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())