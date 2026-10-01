"""Q1-T13：给已生成的 q1_features.npz 补入「样本编号」与「元信息」。

为什么需要这个脚本：
    题面「四、（一）2.(2)」要求"样本编号、模态文件与输出特征是否**一一对应**"，
    「问题1」第三点还要求"序列位置、有效长度、填充规则及其与原始素材的**对应记录**"。
    原 `t7_merge_crossval.py` 的保存语句用了 `if isinstance(v, np.ndarray)`，
    把 `id`(list) 与 `meta`(dict) 一并滤掉，导致提交版 `.npz`（14 键）不含样本编号，
    只能靠外挂 manifest.csv 的行序推断。

    `t7_merge_crossval.py` 已同步修正（今后重跑会自动带 id/meta）。但 Q1 的中间产物
    `output/q1/work/` 已被清理，重跑 t7 需先重做全部特征提取，代价高且可能引入浮点漂移。
    故用本脚本按**与 t7 完全相同的来源**补字段：直接取 `q1_features.pkl` 里 `t7` 当时
    实际写入的 `id` 与 `meta`，保证与 t7 产物逐位一致。

做法（不改任何特征数值）：
    1. 读 `q1_features.pkl` 取 `id` / `meta`
    2. 读 `q1_features.npz` 取全部数组
    3. 重写 npz = 原数组 + id + meta（定长字符串数组，读取无需 allow_pickle）
    4. 复核：重新读取新 npz，逐字段逐位比对，确认特征数组与旧版**完全一致**

输出：覆盖 `output/q1/features/q1_features.npz`（旧版另存 `.npz.bak_<日期>`）
"""

from __future__ import annotations

import logging
import pickle
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t13_add_feature_ids")

PKL = C.FEAT_DIR / "q1_features.pkl"
NPZ = C.FEAT_DIR / "q1_features.npz"
# npz 中原有的数值字段（补字段前后都必须逐位一致）
ARRAY_KEYS: Tuple[str, ...] = (
    "text", "audio", "vision",
    "text_masks", "audio_masks", "vision_masks", "vision_success",
    "position_times", "duration_sec",
    "text_lengths", "audio_lengths", "vision_lengths",
    "regression_labels", "classification_labels",
)


def load_source() -> Tuple[List[str], Dict[str, Any]]:
    """从 pkl 取 t7 当时写入的 id 与 meta。"""
    with PKL.open("rb") as fh:
        d = pickle.load(fh)
    ids = [str(s) for s in d["id"]]
    meta = d["meta"]
    logger.info("pkl 读取完成：id=%d 条，meta 键=%s", len(ids), list(meta.keys()))
    return ids, meta


def rewrite_npz(ids: List[str], meta: Dict[str, Any], old: Dict[str, np.ndarray]) -> None:
    """把 id/meta 与原有数组一起写入 npz。"""
    maxlen = max(len(s) for s in ids)
    import json

    np.savez_compressed(
        NPZ,
        id=np.asarray(ids, dtype=f"<U{maxlen}"),
        meta=np.asarray(json.dumps(meta, ensure_ascii=False)),
        **old,
    )
    logger.info("npz 已重写：%s（%.2f MB）", NPZ.name, NPZ.stat().st_size / 1e6)


def verify(old: Dict[str, np.ndarray], ids: List[str], meta: Dict[str, Any]) -> bool:
    """复核新 npz：特征数组逐位一致 + id/meta 可读且正确。"""
    ok = True
    with np.load(NPZ, allow_pickle=False) as z:
        keys = set(z.keys())
        for k in ("id", "meta"):
            if k not in keys:
                logger.error("复核失败：新 npz 缺字段 %s", k)
                ok = False
        if "id" in keys:
            got = [str(s) for s in z["id"]]
            same = got == ids
            logger.info("id 字段：%d 条，与源一致 = %s；样例 %s", len(got), same, got[:2])
            ok &= same
        if "meta" in keys:
            import json

            m = json.loads(str(z["meta"]))
            same_m = m == meta
            logger.info("meta 字段：可 json 解析，与源一致 = %s；键 %s", same_m, list(m.keys()))
            ok &= same_m
        for k in ARRAY_KEYS:
            if k not in keys:
                logger.error("复核失败：新 npz 缺数组 %s", k)
                ok = False
                continue
            a, b = z[k], old[k]
            if a.shape != b.shape:
                logger.error("复核失败：%s 形状 %s != %s", k, a.shape, b.shape)
                ok = False
                continue
            if a.dtype != b.dtype:
                logger.error("复核失败：%s dtype %s != %s", k, a.dtype, b.dtype)
                ok = False
                continue
            if not np.array_equal(a, b, equal_nan=True):
                logger.error("复核失败：%s 数值不一致", k)
                ok = False
    logger.info("特征数组逐位一致 = %s", ok)
    return ok


def main() -> int:
    if not PKL.is_file() or not NPZ.is_file():
        logger.error("缺少输入：%s / %s", PKL, NPZ)
        return 1

    ids, meta = load_source()

    with np.load(NPZ, allow_pickle=False) as z:
        old = {k: z[k] for k in z.keys()}
    logger.info("旧 npz 字段 %d 个：%s", len(old), sorted(old.keys()))

    stamp = datetime.now().strftime("%Y%m%d")
    bak = NPZ.with_suffix(f".npz.bak_{stamp}")
    shutil.copy2(NPZ, bak)
    logger.info("旧版已备份 -> %s", bak.name)

    rewrite_npz(ids, meta, old)

    if not verify(old, ids, meta):
        logger.error("复核未通过，回滚")
        shutil.copy2(bak, NPZ)
        return 2

    logger.info("完成：%s 现含 %d 个字段（新增 id / meta）", NPZ.name, len(old) + 2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
