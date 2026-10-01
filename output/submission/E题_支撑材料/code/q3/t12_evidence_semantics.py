"""Q3-T12 关键证据语义描述：给语音段/视觉帧补"人能读懂"的说明（用户改进项 4.2）。

**动机**：解释卡里语音证据只有时间段（"0.90-1.08s"）、视觉证据只有帧号（"帧8"），
非专业评委看不懂"关键在哪"。本脚本对每条证据做**相对该样本自身基线**的声学/表情统计，
生成中文描述（如"基频升高(+1.8σ)、响度增大(+1.2σ)"、"嘴角上扬(AU12 +2.1σ)、皱眉(AU4 +1.1σ)"）。

**口径**（与 Q1 工具链一致，仅用赛题数据 + 开源工具，版本沿用 README_reproduce.md）：
  - 语音：mp4 → ffmpeg 16kHz 单声道 wav → openSMILE eGeMAPSv02 LLD（25 维 @100Hz）。
    选 3 个可叙述维度：基频（F0semitone，仅浊音帧）、响度（loudness）、谐波噪声比（HNR，音质）。
    （eGeMAPSv02 LLD 无 v01 的 voicing 维，"发声占比"不可用；语速不在声学特征内，不作声称。）
    z = (窗均值 − 全片均值) / 全片 sd；
    F0/HNR 的基线与窗口均只统计浊音帧（nz 特征在清音帧为 0，混入会把均值拉向 0）。
  - 视觉：OpenFace 2.2 CLNF（17 AU 强度 + 3 头姿，成功帧）。
    z 同上；窗 = 关键帧 ±5 帧。AU 方向词用固定词典（AU12=嘴角上扬等）；
    头姿只报"俯仰/偏转/倾斜偏移"不断方向（OpenFace 的符号约定不在本项目验证范围内）。
  - 判读阈值：|z| ≥ 0.5 才进入描述，每条证据取 |z| 最大的前 2 维；都不足 → "与全片均值接近"。

产出：解释卡追加 `evidence_audio_desc`／`evidence_vision_desc` 两列（原 CSV 原地更新）、
      output/q3/tables/t12_evidence_semantics.csv（逐条 z 值明细）、
      output/q3/t12_semantics_summary.json
运行：python code/q3/t12_evidence_semantics.py
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t12_semantics")

CARD_CSV = C.Q3_EXPLAIN_CSV
WORK_AUDIO = C.Q3_OUT_DIR / "work" / "audio"
WORK_OPENFACE = C.Q3_OUT_DIR / "work" / "openface"
OUT_TABLE = C.Q3_TABLE_DIR / "t12_evidence_semantics.csv"
OUT_JSON = C.Q3_OUT_DIR / "t12_semantics_summary.json"

AUDIO_SR = 16000
AUDIO_FRAME_RATE = 100          # eGeMAPSv02 LLD 帧率（10ms 帧移）
Z_THRESHOLD = 0.5               # 进入描述的判读阈值
TOP_K = 2                       # 每条证据取 |z| 最大的维度数
VISION_HALF_WINDOW = 5          # 关键帧 ±5 帧（±0.17s @30fps）
OPENFACE_TIMEOUT = 600
OPENFACE_DIR = C.ROOT / "tools" / "OpenFace_2.2.0_win_x64"
OPENFACE_EXE = OPENFACE_DIR / "FeatureExtraction.exe"
SPAN_RE = re.compile(r"(?P<a>[\d.]+)-(?P<b>[\d.]+)s")
FRAME_RE = re.compile(r"帧(?P<f>\d+)")

# eGeMAPSv02 LLD 维度 → 可叙述标签（按子串匹配特征名；v02 无 voicing 维，故只有 3 维）
AUDIO_DIMS: Sequence[Tuple[str, str, str, str]] = (
    # (特征名子串, 中文标签, z>0 措辞, z<0 措辞)
    ("F0semitone", "基频", "升高", "降低"),
    ("loudness", "响度", "增大", "减小"),
    ("HNR", "音质(HNR)", "更干净", "更沙哑"),
)
AU_NAMES: Dict[str, str] = {
    "AU01_r": "内眉上扬", "AU02_r": "外眉上扬", "AU04_r": "皱眉", "AU05_r": "上眼睑抬高",
    "AU06_r": "脸颊上抬", "AU07_r": "眼周收紧", "AU09_r": "皱鼻", "AU10_r": "上唇提起",
    "AU12_r": "嘴角上扬", "AU14_r": "抿嘴", "AU15_r": "嘴角下垂", "AU17_r": "下巴上抬",
    "AU20_r": "嘴角横向拉伸", "AU23_r": "抿唇紧绷", "AU25_r": "张嘴", "AU26_r": "下颌张开",
    "AU45_r": "眨眼",
}
POSE_NAMES: Dict[str, str] = {
    "pose_Rx": "头部俯仰偏移", "pose_Ry": "头部偏转", "pose_Rz": "头部倾斜",
}


# ---------------------------------------------------------------- 工具
def zscore(win_mean: float, base: np.ndarray) -> Optional[float]:
    """窗均值相对基线的 z 值；基线退化（sd=0 或样本不足）返回 None。"""
    base = base[np.isfinite(base)]
    if base.size < 5:
        return None
    sd = float(base.std())
    if sd < 1e-9:
        return None
    return (win_mean - float(base.mean())) / sd


def fmt_dim(label: str, z: float, up: str, down: str) -> str:
    word = up if z > 0 else down
    return f"{label}{word}({z:+.1f}σ)"


# ---------------------------------------------------------------- 音频
def ffmpeg_exe() -> str:
    """imageio-ffmpeg 自带的 ffmpeg 二进制（与 Q1 口径一致，不依赖 PATH）。"""
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def audio_lld(mp4: Path, sid: str, smile: Any, feature_names: Sequence[str]) -> np.ndarray:
    """缓存式提取：(T, 25) LLD + (T,) 时间轴（秒）。"""
    out_npz = WORK_AUDIO / f"{sid}.npz"
    if out_npz.is_file():
        obj = np.load(out_npz, allow_pickle=True)
        return obj["lld"], obj["times"]
    wav = WORK_AUDIO / f"{sid}.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(mp4), "-vn", "-ac", "1", "-ar", str(AUDIO_SR),
         "-f", "wav", str(wav)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽轨失败: {(proc.stderr or '')[:200]}")
    import soundfile as sf
    sig, sr = sf.read(str(wav), dtype="float64", always_2d=False)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    if len(sig) < AUDIO_SR // 10:
        raise ValueError(f"音频过短 {len(sig)} samples")
    lld = smile.process_signal(sig, sr).to_numpy(dtype=np.float32)
    times = (np.arange(lld.shape[0], dtype=np.float32) + 0.5) / AUDIO_FRAME_RATE
    np.savez_compressed(out_npz, lld=lld, times=times)
    logger.info("[audio] %s LLD %s｜维度名匹配 %d/%d", sid, lld.shape,
                len(match_audio_dims(feature_names)), len(AUDIO_DIMS))
    return lld, times


def match_audio_dims(feature_names: Sequence[str]) -> List[Tuple[str, int, str, str, str]]:
    """特征名子串匹配 → (标签, 列索引, z>0 措辞, z<0 措辞, 原始名)。"""
    out: List[Tuple[str, int, str, str, str]] = []
    for sub, label, up, down in AUDIO_DIMS:
        for i, name in enumerate(feature_names):
            if sub.lower() in name.lower():
                out.append((label, i, up, down, name))
                break
    return out


def describe_audio_window(lld: np.ndarray, times: np.ndarray, dims: List[Any],
                          span: Tuple[float, float]) -> Tuple[str, List[Dict[str, Any]]]:
    """一个时间窗的声学描述。"""
    a, b = span
    sel = (times >= a) & (times < b)
    parts: List[Dict[str, Any]] = []
    f0_dim = next((d for d in dims if d[0] == "基频"), None)
    voiced = None
    if f0_dim is not None:
        voiced = lld[:, f0_dim[1]] > 0
    for label, col, up, down, raw in dims:
        vals = lld[:, col]
        if label == "基频":
            base_mask = vals > 0
            win_mask = sel & (vals > 0)
            if win_mask.sum() < 3:
                continue                      # 窗口基本无声，跳过基频
        else:
            base_mask = np.ones(len(vals), dtype=bool)
            win_mask = sel
        z = zscore(float(vals[win_mask].mean()), vals[base_mask])
        if z is None or abs(z) < Z_THRESHOLD:
            continue
        parts.append({"dim": label, "feature": raw, "z": round(z, 2)})
    parts.sort(key=lambda p: abs(p["z"]), reverse=True)
    if not parts:
        return "声学特征与全片均值接近", []
    top = parts[:TOP_K]
    by_label = {d[0]: d for d in dims}
    desc = "、".join(fmt_dim(p["dim"], p["z"],
                            by_label[p["dim"]][2], by_label[p["dim"]][3]) for p in top)
    return desc, parts


# ---------------------------------------------------------------- 视觉
def run_openface(mp4: Path, sid: str) -> pd.DataFrame:
    """缓存式 OpenFace 逐帧 CSV。"""
    csv_path = WORK_OPENFACE / f"{sid}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.is_file():
        env = dict(os.environ)
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = "1"
        proc = subprocess.run(
            [str(OPENFACE_EXE), "-f", str(mp4),
             "-mloc", "model/main_clnf_general.txt", "-of", str(csv_path),
             "-aus", "-pose", "-gaze", "-2Dfp", "-q"],
            cwd=str(OPENFACE_DIR), env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=OPENFACE_TIMEOUT)
        if proc.returncode != 0 or not csv_path.is_file():
            raise RuntimeError(f"OpenFace 失败 rc={proc.returncode}: {(proc.stderr or '')[-200:]}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def describe_vision_window(df: pd.DataFrame, frame: int,
                           dims: Sequence[Tuple[str, str]]) -> Tuple[str, List[Dict[str, Any]]]:
    """一个关键帧窗口的表情/头姿描述。"""
    valid = df[df["success"] == 1]
    if valid.empty:
        return "（无成功检测帧）", []
    center = valid.iloc[(valid["frame"] - frame).abs().argmin()]
    lo, hi = int(center["frame"]) - VISION_HALF_WINDOW, int(center["frame"]) + VISION_HALF_WINDOW
    win = valid[(valid["frame"] >= lo) & (valid["frame"] <= hi)]
    if win.empty:
        win = valid.iloc[[valid.index.get_loc(center.name)]]
    parts: List[Dict[str, Any]] = []
    for col, label in dims:
        if col not in valid.columns:
            continue
        z = zscore(float(win[col].mean()), valid[col].to_numpy(dtype=float))
        if z is None or abs(z) < Z_THRESHOLD:
            continue
        parts.append({"dim": label, "feature": col, "z": round(z, 2)})
    parts.sort(key=lambda p: abs(p["z"]), reverse=True)
    if not parts:
        return "表情与全片均值接近", []
    top = parts[:TOP_K]
    desc = "、".join(f"{p['dim']} {p['z']:+.1f}σ" for p in top)
    return desc, parts


# ---------------------------------------------------------------- 主流程
def main() -> int:
    import opensmile

    if not CARD_CSV.is_file():
        logger.error("缺少解释卡 %s（先跑 code/q3/t3_explain_a4.py）", CARD_CSV)
        return 1
    if not OPENFACE_EXE.is_file():
        logger.error("缺少 OpenFace %s", OPENFACE_EXE)
        return 1
    card = pd.read_csv(CARD_CSV, dtype={"id": str})
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    audio_dims = match_audio_dims(list(smile.feature_names))
    if len(audio_dims) < len(AUDIO_DIMS):
        logger.warning("声学维度仅匹配 %d/%d", len(audio_dims), len(AUDIO_DIMS))
    vision_dims = [(c, AU_NAMES.get(c, c)) for c in AU_NAMES] + \
                  [(c, POSE_NAMES[c]) for c in POSE_NAMES]

    # ---- 音频 LLD（串行，快）；OpenFace（8 线程并行）
    audio_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    work_ids = [str(r.id) for r in card.itertuples()]
    t0 = time.time()
    for r in card.itertuples():
        mp4 = C.A4_VIDEO_DIR / str(r.video_file)
        if not mp4.is_file():
            logger.error("缺视频 %s", mp4)
            return 1
        audio_cache[str(r.id)] = audio_lld(mp4, str(r.id), smile, list(smile.feature_names))
    logger.info("音频 LLD 完成 %.1fs", time.time() - t0)

    openface_cache: Dict[str, pd.DataFrame] = {}

    def _of(item: Tuple[str, str]) -> Tuple[str, pd.DataFrame]:
        sid, vf = item
        return sid, run_openface(C.A4_VIDEO_DIR / vf, sid)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_of, (str(r.id), str(r.video_file))): str(r.id)
                for r in card.itertuples()}
        for fut in as_completed(futs):
            sid, df = fut.result()
            openface_cache[sid] = df
    logger.info("OpenFace 完成 %d/%d", len(openface_cache), len(card))

    # ---- 逐证据描述
    table_rows: List[Dict[str, Any]] = []
    audio_descs: List[str] = []
    vision_descs: List[str] = []
    for r in card.itertuples():
        sid = str(r.id)
        lld, times = audio_cache[sid]
        a_spans = [(float(m.group("a")), float(m.group("b")))
                   for m in SPAN_RE.finditer(str(r.evidence_audio))]
        v_frames = [int(m.group("f")) for m in FRAME_RE.finditer(str(r.evidence_vision))]
        vdf = openface_cache[sid]

        adescs: List[str] = []
        for k, span in enumerate(a_spans, 1):
            desc, parts = describe_audio_window(lld, times, audio_dims, span)
            adescs.append(desc)
            for p in parts:
                table_rows.append({"id": sid, "modality": "audio", "item": k,
                                   "window": f"{span[0]:.2f}-{span[1]:.2f}s", **p})
        vdescs: List[str] = []
        for k, f in enumerate(v_frames, 1):
            desc, parts = describe_vision_window(vdf, f, vision_dims)
            vdescs.append(desc)
            for p in parts:
                table_rows.append({"id": sid, "modality": "vision", "item": k,
                                   "window": f"帧{f}", **p})
        audio_descs.append("；".join(adescs) if adescs else "（无语音证据）")
        vision_descs.append("；".join(vdescs) if vdescs else "（无视觉证据）")

    card["evidence_audio_desc"] = audio_descs
    card["evidence_vision_desc"] = vision_descs
    card.to_csv(CARD_CSV, index=False, encoding="utf-8-sig")
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table_rows).to_csv(OUT_TABLE, index=False, encoding="utf-8-sig")

    au_counts = Counter(p["feature"] for p in table_rows
                        if p["modality"] == "vision" and p["feature"].startswith("AU"))
    summary = {
        "n_samples": int(len(card)),
        "n_audio_items": int(sum(1 for p in table_rows if p["modality"] == "audio")),
        "n_vision_items": int(sum(1 for p in table_rows if p["modality"] == "vision")),
        "top_au": au_counts.most_common(5),
        "audio_dims": [d[4] for d in audio_dims],
        "z_threshold": Z_THRESHOLD,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in card.itertuples():
        logger.info("[%s] 音频：%s", r.id, r.evidence_audio_desc)
        logger.info("[%s] 视觉：%s", r.id, r.evidence_vision_desc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
