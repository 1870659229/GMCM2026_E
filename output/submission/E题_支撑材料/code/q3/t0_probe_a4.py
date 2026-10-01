"""Q3-T0 附件4 结构探测：确认字段、样本量、视频元数据（fps/时长/帧数）。

为什么需要这一步：附件4 对齐版 pkl **不含 position_times**（与附件1 自产特征不同），
Q3 要把 50 个位置映射回"原始语音时段 / 视觉帧号"，必须先从 mp4 实测时长与 fps。

产出：
  output/q3/tables/t0_a4_probe.txt       —— 结构与口径记录（论文可复现性）
  output/q3/tables/t0_a4_video_meta.csv  —— 逐样本 id / 文件名 / 时长 / fps / 帧数

运行：python code/q3/t0_probe_a4.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402  （Q2 配置，Q3 复用）
import t1_missing as M  # noqa: E402
from t0_data import load_a4_aligned  # noqa: E402

DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}\.\d+)")
FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*fps")


def _ffmpeg_exe() -> str:
    """imageio-ffmpeg 自带的 ffmpeg 可执行文件（与 Q1 口径一致）。"""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path: Path) -> Dict[str, Any]:
    """用 `ffmpeg -i` 的 stderr 解析容器级时长与帧率。"""
    proc = subprocess.run(
        [_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    text = proc.stderr or ""
    meta: Dict[str, Any] = {"probe_ok": False, "duration_sec": np.nan, "fps": np.nan}
    if (m := DURATION_RE.search(text)) is not None:
        h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
        meta["duration_sec"] = round(h * 3600 + mi * 60 + s, 4)
        meta["probe_ok"] = True
    if (m := FPS_RE.search(text)) is not None:
        meta["fps"] = float(m.group(1))
    return meta


def main() -> int:
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    # ---------------- 1. 附件4 pkl 结构 ----------------
    items = load_a4_aligned()
    lines.append(f"[附件4 对齐版] 样本数 n={len(items)}")
    s0 = items[0]
    lines.append("[字段] " + json.dumps(
        {k: (list(v.shape) if isinstance(v, np.ndarray) else f"<{type(v).__name__}>")
         for k, v in s0.items()}, ensure_ascii=False))
    lines.append(f"[样例] id={s0['id']}  raw_text={s0['raw_text'][:120]!r}")
    lines.append(f"[掩码有效位置] text={s0['text_mask'].sum() if 'text_mask' in s0 else 'n/a'}")
    tb = np.asarray(s0["text_bert"], dtype=np.int64)
    lines.append(f"[text_bert] shape={tb.shape} 非零 token 数={int((tb[1] > 0).sum())}")

    # 逐样本：有效位置统计（分析"证据定位"可用的位置范围）
    rows: List[Dict[str, Any]] = []
    for it in items:
        audio, vision = np.asarray(it["audio"]), np.asarray(it["vision"])
        tb_i = np.asarray(it["text_bert"], dtype=np.int64)
        rows.append({
            "id": it["id"],
            "raw_text": it["raw_text"],
            "n_valid_text": int((tb_i[1] > 0).sum()),
            "n_valid_audio": M.nonzero_count(audio),
            "n_valid_vision": M.nonzero_count(vision),
            "seg_audio": len(M.zero_segments(audio)),
            "seg_vision": len(M.zero_segments(vision)),
        })
    stat = pd.DataFrame(rows)
    lines.append(f"[有效位置] text mean={stat['n_valid_text'].mean():.1f} "
                 f"audio mean={stat['n_valid_audio'].mean():.1f} "
                 f"vision mean={stat['n_valid_vision'].mean():.1f}")

    # ---------------- 2. 视频元数据 ----------------
    vids = sorted(C.A4_VIDEO_DIR.glob("*.mp4"))
    lines.append(f"[附件4 视频] 目录={C.A4_VIDEO_DIR.name}  文件数={len(vids)}")
    vmap: Dict[str, Path] = {}
    for v in vids:
        vmap[v.stem.replace("附件4_", "").replace("_video", "")] = v

    for rec in rows:
        key = str(rec["id"])
        path: Optional[Path] = vmap.get(key) or vmap.get(key.replace("附件4_", ""))
        rec["video_file"] = path.name if path else ""
        if path is None:
            rec.update({"probe_ok": False, "duration_sec": np.nan, "fps": np.nan})
            continue
        rec.update(probe_video(path))

    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(C.Q3_A4_VIDEO_META, index=False, encoding="utf-8-sig")
    matched = int(meta_df["video_file"].astype(bool).sum())
    ok = meta_df["probe_ok"].fillna(False).sum()
    lines.append(f"[视频匹配] {matched}/{len(rows)} 条找到对应 mp4，ffmpeg 探测成功 {int(ok)} 条")
    if ok:
        lines.append(f"[时长] min={meta_df['duration_sec'].min():.3f}s "
                     f"median={meta_df['duration_sec'].median():.3f}s "
                     f"max={meta_df['duration_sec'].max():.3f}s")
        lines.append(f"[fps] 取值={sorted(set(meta_df['fps'].dropna().tolist()))}")

    out_txt = C.Q3_TABLE_DIR / "t0_a4_probe.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n产出: {out_txt}\n      {C.Q3_A4_VIDEO_META}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
