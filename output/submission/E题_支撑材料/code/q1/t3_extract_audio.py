"""Q1-T3：音频模态特征提取。

流程：mp4 --ffmpeg--> 16kHz 单声道 wav --openSMILE eGeMAPSv02 LLD--> (T,25) --> +Δ --> (T,50)

Δ 定义：Δx[t] = x[t+1] - x[t]，末帧置 0（保持长度 T）。
帧率 100 Hz（eGeMAPSv02 sma3 = 10 ms 帧移）。

输出：output/q1/work/audio/<sample>.npz（feats/T/采样率/耗时）
      output/q1/tables/t3_audio_status.csv（逐样本状态）
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t3_extract_audio")

MIN_SAMPLES = C.AUDIO_SR // 10          # 至少 0.1s 音频，否则 openSMILE 无法出帧


def decode_to_wav(mp4: Path, wav: Path) -> None:
    """mp4 → 16kHz 单声道 wav。"""
    wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [C.ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(mp4), "-vn", "-ac", "1", "-ar", str(C.AUDIO_SR),
         "-f", "wav", str(wav)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽轨失败 rc={proc.returncode}: {(proc.stderr or '')[:200]}")


def compute_deltas(feats: np.ndarray) -> np.ndarray:
    """一阶前向差分，末帧置 0。"""
    delta = np.zeros_like(feats)
    if feats.shape[0] > 1:
        delta[:-1] = feats[1:] - feats[:-1]
    return delta


def extract_one(sample: Dict[str, Any], smile: Any) -> Dict[str, Any]:
    sid = sample["id"]
    safe = sid.replace("$_$", "__")
    mp4 = Path(sample["mp4_path"])
    wav = C.WORK_DIR / "audio" / f"{safe}.wav"
    out = C.WORK_DIR / "audio" / f"{safe}.npz"
    rec: Dict[str, Any] = {"id": sid, "status": "ok", "n_lld_frames": -1,
                           "audio_sec": np.nan, "elapsed_sec": np.nan, "error": ""}
    t0 = time.time()
    try:
        decode_to_wav(mp4, wav)
        import soundfile as sf

        sig, sr = sf.read(str(wav), dtype="float64", always_2d=False)
        if sig.ndim > 1:
            sig = sig.mean(axis=1)
        rec["audio_sec"] = round(len(sig) / sr, 4)
        if len(sig) < MIN_SAMPLES:
            raise ValueError(f"音频过短 ({len(sig)} samples < {MIN_SAMPLES})")

        lld = smile.process_signal(sig, sr).to_numpy(dtype=np.float32)
        if lld.shape[1] != C.AUDIO_LLD_DIM:
            raise ValueError(f"LLD 维度异常 {lld.shape[1]} != {C.AUDIO_LLD_DIM}")
        feats = np.concatenate([lld, compute_deltas(lld)], axis=1).astype(np.float32)
        times = (np.arange(feats.shape[0], dtype=np.float32) + 0.5) * (1.0 / C.AUDIO_FRAME_RATE)
        np.savez_compressed(out, feats=feats, times=times,
                            sr=np.int32(sr), n_samples=np.int32(len(sig)))
        rec["n_lld_frames"] = int(feats.shape[0])
    except (RuntimeError, OSError, ValueError, KeyError) as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        logger.error("[失败] %s: %s", sid, rec["error"], exc_info=True)
    finally:
        rec["elapsed_sec"] = round(time.time() - t0, 3)
    return rec


def main() -> int:
    for d in (C.WORK_DIR / "audio", C.TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(C.OUT_DIR / "manifest.csv")

    import opensmile

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
    )
    logger.info("openSMILE eGeMAPSv02 LLD 维度=%d；输出维度=%d (LLD+Δ)",
                len(smile.feature_names), C.AUDIO_DIM)

    records: List[Dict[str, Any]] = []
    t_all = time.time()
    for i, (_, row) in enumerate(man.iterrows(), 1):
        records.append(extract_one(row.to_dict(), smile))
        if i % 20 == 0:
            logger.info("进度 %d/%d  已用 %.1fs", i, len(man), time.time() - t_all)

    st = pd.DataFrame(records)
    st.to_csv(C.TABLE_DIR / "t3_audio_status.csv", index=False, encoding="utf-8-sig")
    ok = int((st["status"] == "ok").sum())
    logger.info("音频提取完成 %d/%d，总耗时 %.1fs", ok, len(st), time.time() - t_all)
    if ok:
        f = st.loc[st["status"] == "ok", "n_lld_frames"]
        logger.info("LLD 帧数: min=%d 中位=%.0f max=%d（帧率 %d Hz）",
                    f.min(), f.median(), f.max(), C.AUDIO_FRAME_RATE)
    if ok < len(st):
        logger.error("失败样本:\n%s", st.loc[st["status"] != "ok", ["id", "error"]].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
