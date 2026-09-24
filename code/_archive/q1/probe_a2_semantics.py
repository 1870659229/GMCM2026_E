"""诊断：附件2 各模态 50 个"位置"的语义，以及我们生成特征的对应关系。

要回答的问题：
  1. 附件2 的 text(50,768) 是"token 序列 + 零填充"还是"时间槽"？行间是否重复？
  2. 附件2 的 audio/vision 零值出现在哪些位置（是否与我们的零/失败位置一致）？
  3. 我们的 text 特征 50 个位置是否有区分度？
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

CLEAN_RE = re.compile(r"[^a-z0-9 ]+")


def norm_text(s: Any) -> str:
    return re.sub(r"\s+", " ", CLEAN_RE.sub(" ", str(s).lower())).strip()


def row_stats(name: str, arr: np.ndarray) -> None:
    norms = np.linalg.norm(arr, axis=1)
    print(f"  [{name}] 逐行 L2 范数: 前10={np.round(norms[:10], 2).tolist()}")
    print(f"       末5={np.round(norms[-5:], 2).tolist()}  零行数={int((norms < 1e-9).sum())}/50")
    d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    print(f"       相邻行差: 前10={np.round(d[:10], 2).tolist()} 重复行对={int((d < 1e-9).sum())}/49")


def main() -> int:
    print("=" * 78)
    print("[1] 附件2 aligned_50.pkl 单样本各模态位置语义")
    print("=" * 78)
    with C.A2_ALIGNED.open("rb") as fh:
        d2 = pickle.load(fh)
    tr = d2["train"]
    for mod in ("text", "audio", "vision"):
        row_stats(f"附件2 {mod}[0]", np.asarray(tr[mod][0], dtype=np.float64))
    print(f"  附件2 id[0] = {tr['id'][0]}    raw_text = {str(tr['raw_text'][0])[:80]}")
    print(f"  text_bert[0] 形状 = {np.asarray(tr['text_bert'][0]).shape}")

    print("\n" + "=" * 78)
    print("[2] 我们生成特征的同一批样本对照")
    print("=" * 78)
    with (C.FEAT_DIR / "q1_features.pkl").open("rb") as fh:
        f1 = pickle.load(fh)
    for mod in ("text", "audio", "vision"):
        row_stats(f"ours {mod}[0]", np.asarray(f1[mod][0], dtype=np.float64))
    print(f"  ours id[0] = {f1['id'][0]}   raw_text = {str(f1['raw_text'][0])[:80]}")

    print("\n" + "=" * 78)
    print("[3] 同源样本：附件2 的 audio/vision 零模式 vs 我们的零/失败模式")
    print("=" * 78)
    a2 = pd.read_excel(C.A2_LABEL)
    a2n = a2["text"].map(norm_text)
    exact: Dict[str, List[int]] = {}
    for idx, t in a2n.items():
        exact.setdefault(t, []).append(int(idx))
    a2["_id"] = a2["video_id"].astype(str) + "$_$" + a2["clip_id"].astype(str)
    idx_by_id = {}
    for split in ("train", "valid", "test"):
        for j, sid in enumerate(d2[split]["id"]):
            idx_by_id[str(sid)] = (split, j)

    hits: List[Dict[str, Any]] = []
    for k, (sid, t) in enumerate(zip(f1["id"], [norm_text(x) for x in f1["raw_text"]])):
        if t not in exact:
            continue
        r = exact[t][0]
        a2_id = a2.loc[r, "_id"]
        if a2_id not in idx_by_id:
            continue
        split, j = idx_by_id[a2_id]
        theirs_a = np.asarray(d2[split]["audio"][j], dtype=np.float64)
        theirs_v = np.asarray(d2[split]["vision"][j], dtype=np.float64)
        za = np.all(np.isclose(theirs_a, 0.0), axis=-1)
        zv = np.all(np.isclose(theirs_v, 0.0), axis=-1)
        ours_v_zero = np.all(np.isclose(f1["vision"][k], 0.0), axis=-1)
        agree_v = float((ours_v_zero == zv).mean())
        hits.append({
            "id": sid, "a2_id": a2_id, "split": split,
            "theirs_audio_zero": int(za.sum()), "theirs_vision_zero": int(zv.sum()),
            "ours_vision_zero": int(ours_v_zero.sum()),
            "agree_vision_zero": round(agree_v, 3),
            "ours_vis_success_mean": round(float(f1["vision_success"][k].mean()), 3),
        })
    df = pd.DataFrame(hits)
    print(f"  严格文本匹配且 id 可定位的样本数: {len(df)}")
    if len(df):
        print(df.to_string(index=False))
        print(f"\n  vision 零模式一致率: 中位={df['agree_vision_zero'].median():.3f}")
    del d2
    return 0


if __name__ == "__main__":
    sys.exit(main())
