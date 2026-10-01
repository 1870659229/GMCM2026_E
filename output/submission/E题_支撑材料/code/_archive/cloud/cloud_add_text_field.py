"""云端为精简版附件2 补回 `text` 字段（供 t13 M3S 等"冻特征主干"脚本使用）。

**为什么需要**：`t12_make_lite_data.py` 为把上传体积从 948 MB 压到 137 MB，去掉了 t8 用不到的
`text` 字段。但 t13（M3S）与其他冻特征主干脚本的是**预计算 text 特征**。本脚本用 BERT 对
`text_bert` 重新编码补回该字段——实测与官方 `text` 逐位置 **Pearson = 1.000000**（见
`tables/t0_text_encoding_verify.csv`），因此数值等价，差异仅在浮点精度量级。

产出：/root/gmcm/data/a2_with_text.pkl
运行：python /root/gmcm/cloud_add_text_field.py
"""

from __future__ import annotations

import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

sys.path.insert(0, "/root/gmcm/code/q2")
import t0_data as D  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("add_text")

OUT_PATH = Path("/root/gmcm/data/a2_with_text.pkl")
ENCODE_BATCH = 128


def main() -> int:
    if OUT_PATH.is_file():
        logger.info("%s 已存在（%.1f MB），跳过", OUT_PATH, OUT_PATH.stat().st_size / 1048576)
        return 0
    t_start = time.time()
    a2 = D.load_a2()
    _, bert = D.load_bert()
    out: Dict[str, Dict[str, Any]] = {}
    for name, split in a2.items():
        tb = np.asarray(split["text_bert"], dtype=np.int64)
        logger.info("[%s] 编码 %d 条 ...", name, tb.shape[0])
        new_split = dict(split)
        new_split["text"] = D.encode_text_bert(bert, tb, batch_size=ENCODE_BATCH)
        out[name] = new_split
        logger.info("[%s] text %s", name, new_split["text"].shape)
    with OUT_PATH.open("wb") as fh:
        pickle.dump(out, fh, protocol=4)
    logger.info("产出 → %s（%.1f MB，用时 %.0fs）",
                OUT_PATH, OUT_PATH.stat().st_size / 1048576, time.time() - t_start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
