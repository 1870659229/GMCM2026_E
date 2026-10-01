"""为云端上传裁剪附件2：去掉本任务用不到的 `text` 字段（748 MB → 约 0）。

**为什么可以去掉**：t8 多模态联合微调**不使用**附件2 预计算的 `text` 特征——
text 侧统一由 BERT 对 `text_bert` 现场编码（与附件3 的推理口径一致）。
实测 BERT(text_bert) 与官方 `text` 逐位置 **Pearson = 1.000000**，故两者等价。
（注意：冻结特征主干 `t5_full.py` 用的是 `text`，因此本精简版**只够跑 t8**，
 云端不跑 t5_full；若要跑，需另用完整 `aligned_50.pkl`。）

保留字段：text_bert / audio / vision / regression_labels / classification_labels /
         annotations / id / raw_text / *_lengths
去除字段：text（(N,50,768) float32，是 748 MB 体积的绝对来源）

预期体积：audio 71.8 MB + vision 34.0 MB + text_bert 5.8 MB ≈ 112 MB

产出：output/q2/cloud/a2_lite.pkl
运行：python code/q2/t12_make_lite_data.py
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t12_lite")

DROPPED_KEY = "text"
# 原始 pkl 里 audio/vision 以 float64 存储，而 `a2_split_to_arrays` 读取时一律转 float32，
# 故按 float32 落盘完全等价，可直接省掉一半体积。
FLOAT32_KEYS = ("audio", "vision")
PICKLE_PROTOCOL = 4
OUT_DIR_NAME = "cloud"
OUT_NAME = "a2_lite.pkl"


def slim_split(split: Dict[str, Any]) -> Dict[str, Any]:
    """去除指定字段、并把浮点特征降为 float32 后的 split 副本。"""
    out = {k: v for k, v in split.items() if k != DROPPED_KEY}
    for key in FLOAT32_KEYS:
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float32)
    return out


def main() -> int:
    out_dir = C.OUT_DIR / OUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUT_NAME
    src_mb = C.A2_ALIGNED.stat().st_size / 1048576
    logger.info("读取 %s（%.1f MB）", C.A2_ALIGNED.name, src_mb)

    with C.A2_ALIGNED.open("rb") as fh:
        data: Dict[str, Dict[str, Any]] = pickle.load(fh)

    slim: Dict[str, Dict[str, Any]] = {}
    for name, split in data.items():
        dropped = sorted(set(split) & {DROPPED_KEY})
        kept = slim_split(split)
        slim[name] = kept
        logger.info("[%s] 样本 %d；去除 %s；保留 %d 个字段：%s",
                    name, len(kept.get("id", [])), dropped or "无", len(kept),
                    ", ".join(sorted(kept)))

    with out_path.open("wb") as fh:
        pickle.dump(slim, fh, protocol=PICKLE_PROTOCOL)

    size_mb = out_path.stat().st_size / 1048576
    logger.info("产出 → %s（%.1f MB，为原文件的 %.0f%%）",
                out_path, size_mb, 100 * size_mb / max(src_mb, 1e-6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
