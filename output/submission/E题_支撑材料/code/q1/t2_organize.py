"""Q1-T2：整理附件1 数据清单与视频元数据。

输出 output/q1/manifest.csv（100 行），字段直接支撑题面要求的
"样本编号、模态类型、原始有效时长、特征维度、对齐粒度"汇总表。

元数据来源：ffmpeg -i 解析（容器级时长/fps/分辨率/音轨）+ cv2 计数交叉校验。
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t2_organize")

DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}\.\d+)")
VIDEO_RE = re.compile(r"Video:\s*\w+.*?(\d{2,5})x(\d{2,5})")
FPS_RE = re.compile(r"([\d.]+)\s*(?:fps|tbr)")
AUDIO_RE = re.compile(r"Stream #\d+:\d+.*?: Audio:")


def parse_ffmpeg_stderr(text: str) -> Dict[str, Any]:
    """从 ffmpeg -i 的 stderr 中解析容器信息。"""
    meta: Dict[str, Any] = {"duration_sec": None, "fps": None,
                            "width": None, "height": None, "has_audio": False}
    if (m := DURATION_RE.search(text)) is not None:
        h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
        meta["duration_sec"] = h * 3600 + mi * 60 + s
    if (m := VIDEO_RE.search(text)) is not None:
        meta["width"], meta["height"] = int(m.group(1)), int(m.group(2))
    video_line = next((ln for ln in text.splitlines() if "Video:" in ln), "")
    if (m := FPS_RE.search(video_line)) is not None:
        meta["fps"] = float(m.group(1))
    meta["has_audio"] = AUDIO_RE.search(text) is not None
    return meta


def probe_video(path: Path) -> Dict[str, Any]:
    """调用 ffmpeg 探测单个视频，并用 cv2 交叉校验帧数。"""
    rec: Dict[str, Any] = {"probe_ok": False, "probe_error": ""}
    try:
        proc = subprocess.run(
            [C.ffmpeg_exe(), "-hide_banner", "-i", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        rec.update(parse_ffmpeg_stderr(proc.stderr or ""))
        rec["probe_ok"] = rec["duration_sec"] is not None
    except (subprocess.SubprocessError, OSError) as e:
        rec["probe_error"] = f"{type(e).__name__}: {e}"
        logger.warning("ffmpeg 探测失败 %s: %s", path.name, rec["probe_error"])

    rec["n_frames_cv2"] = -1
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            rec["n_frames_cv2"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not rec.get("fps"):
                rec["fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
    except (ImportError, OSError, AttributeError) as e:
        logger.warning("cv2 读取失败 %s: %s: %s", path.name, type(e).__name__, e)
    return rec


def polarity_of(label: float) -> str:
    if label < 0:
        return "Negative"
    if label > 0:
        return "Positive"
    return "Neutral"


def build_manifest() -> pd.DataFrame:
    df = pd.read_excel(C.LABEL_100)
    video_root = C.LABEL_100.parent
    rows: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        vid, cid = str(r["video_id"]), str(r["clip_id"])
        mp4 = video_root / vid / f"{cid}.mp4"
        rows.append({
            "id": f"{vid}$_${cid}",
            "video_id": vid,
            "clip_id": cid,
            "text": r["text"],
            "label": float(r["label"]),
            "annotation": str(r["annotation"]),
            "polarity_derived": polarity_of(float(r["label"])),
            "mp4_path": str(mp4),
            "exists": mp4.exists(),
            "size_mb": round(mp4.stat().st_size / 1e6, 3) if mp4.exists() else 0.0,
        })
    logger.info("清单构建完成: %d 条, 缺失文件 %d 个",
                len(rows), sum(1 for r in rows if not r["exists"]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        metas = list(pool.map(lambda p: probe_video(Path(p)), [r["mp4_path"] for r in rows]))
    for r, m in zip(rows, metas):
        r.update(m)
    return pd.DataFrame(rows)


def main() -> int:
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    man = build_manifest()
    out = C.OUT_DIR / "manifest.csv"
    man.to_csv(out, index=False, encoding="utf-8-sig")

    logger.info("写出: %s", out)
    ok = int(man["probe_ok"].sum())
    logger.info("ffmpeg 探测成功 %d/%d", ok, len(man))
    dur = man["duration_sec"].dropna()
    if not dur.empty:
        logger.info("时长(s): min=%.3f 中位=%.3f max=%.3f（题面标称 2.648~34.567）",
                    dur.min(), dur.median(), dur.max())
    fps = man["fps"].dropna().round(3)
    logger.info("fps 取值分布: %s", fps.value_counts().head(6).to_dict())
    logger.info("分辨率分布: %s",
                man.groupby(["width", "height"]).size().to_dict())
    logger.info("含音轨样本: %d/%d", int(man["has_audio"].sum()), len(man))
    logger.info("标注文件 annotation 与 label 推导一致性: %d/%d",
                int((man["annotation"] == man["polarity_derived"]).sum()), len(man))
    mism = man.loc[man["annotation"] != man["polarity_derived"], ["id", "label", "annotation"]]
    if len(mism):
        logger.warning("不一致样本:\n%s", mism.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
