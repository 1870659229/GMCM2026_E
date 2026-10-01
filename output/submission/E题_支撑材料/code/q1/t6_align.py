"""Q1-T6：词级 CTC 强制对齐 + 统一 50 位置重采样。

两级对齐（对应方案 §5.3）：
  第一级：wav2vec2-base-960h 字符级 CTC logits + 自实现 Viterbi 强制对齐
          → 每个字符的帧区间 → 每个词的发音区间 [t_start, t_end)
  第二级：统一时间轴 τ_i = (i+0.5)/50 · T_s，三模态在该轴上重采样
          - 文本：τ_i 落入的词（无词覆盖时取时间最近词，mask=1）
          - 音频/视觉：在各自帧序列上线性插值

自实现 CTC 对齐的理由：ctc-segmentation 无 Python 3.13 预编译包，
自实现 Viterbi 无编译依赖、逻辑显式可复核（题面要求"对齐规则与实现逻辑"可核验）。

输出：output/q1/features/q1_features.pkl
      output/q1/tables/t6_align_status.csv
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t6_align")

NEG_INF = -1e30
BLANK_ID = 0                       # wav2vec2-base-960h 的 blank = <pad>
WAV2VEC_FRAME_SEC = 0.02           # conv 下采样 320 samples @16kHz = 20ms


# ----------------------------------------------------------------- 音频/特征读取
def load_wav(sample_id: str) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    wav = C.WORK_DIR / "audio" / f"{sample_id.replace('$_$', '__')}.wav"
    sig, sr = sf.read(str(wav), dtype="float64", always_2d=False)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    return sig, int(sr)


def load_npz(name: str) -> Dict[str, Any]:
    path = C.WORK_DIR / name
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------- CTC 强制对齐
def compute_log_probs(waveform: np.ndarray, model: Any) -> np.ndarray:
    """wav2vec2 前向 → 逐帧 log 概率 (T, 32)。"""
    import torch

    with torch.no_grad():
        logits = model(torch.from_numpy(waveform).float().unsqueeze(0)).logits[0]
        return torch.log_softmax(logits, dim=-1).numpy().astype(np.float64)


def viterbi_ctc(log_probs: np.ndarray, targets: List[int]) -> Optional[np.ndarray]:
    """CTC 强制对齐的 Viterbi 解码，返回每帧所对应的扩展状态索引 (T,)。

    扩展状态序列 ext = [blank, t0, blank, t1, blank, ...]，长度 2S+1。
    """
    T, _ = log_probs.shape
    S = len(targets)
    if S == 0 or T == 0:
        return None
    ext = np.full(2 * S + 1, BLANK_ID, dtype=np.int64)
    ext[1::2] = np.asarray(targets, dtype=np.int64)
    L = ext.shape[0]

    dp = np.full(L, NEG_INF)
    bp = np.zeros((T, L), dtype=np.int16)
    dp[0] = log_probs[0, ext[0]]
    if L > 1:
        dp[1] = log_probs[0, ext[1]]

    arange_L = np.arange(L)
    skip_ok = np.zeros(L, dtype=bool)
    skip_ok[2:] = (ext[2:] != BLANK_ID) & (ext[2:] != ext[:-2])

    for t in range(1, T):
        stay = dp
        move1 = np.concatenate([[NEG_INF], dp[:-1]])
        move2 = np.concatenate([[NEG_INF, NEG_INF], dp[:-2]]) if L > 2 else np.full(L, NEG_INF)
        move2 = np.where(skip_ok, move2, NEG_INF)
        cand = np.stack([stay, move1, move2])
        arg = np.argmax(cand, axis=0).astype(np.int16)
        dp = cand[arg, arange_L] + log_probs[t, ext]
        bp[t] = arg

    if dp[L - 1] < NEG_INF / 2 and (L < 2 or dp[L - 2] < NEG_INF / 2):
        return None
    state = L - 1 if (L < 2 or dp[L - 1] >= dp[L - 2]) else L - 2
    path = np.zeros(T, dtype=np.int64)
    # bp 存的是"动作"（0=原地, 1=前移1, 2=前移2），故回溯时做减法得到前一状态
    for t in range(T - 1, -1, -1):
        path[t] = state
        state -= int(bp[t, state])
    return path


def word_time_spans(path: np.ndarray,
                    word_char_counts: List[int]) -> List[Tuple[float, float]]:
    """由状态路径反推每个词的 [start, end) 秒区间。"""
    spans: List[Tuple[float, float]] = []
    cursor = 0
    for n_chars in word_char_counts:
        if n_chars <= 0:
            spans.append((np.nan, np.nan))
            continue
        states = [2 * (cursor + k) + 1 for k in range(n_chars)]
        frames = np.where(np.isin(path, states))[0]
        if frames.size == 0:
            spans.append((np.nan, np.nan))
        else:
            spans.append((float(frames[0]) * WAV2VEC_FRAME_SEC,
                          float(frames[-1] + 1) * WAV2VEC_FRAME_SEC))
        cursor += n_chars
    return spans


def uniform_fallback_spans(word_char_counts: List[int], duration: float) -> List[Tuple[float, float]]:
    """兜底：按字符数比例在整个时长上均匀线性分配词区间。"""
    total = sum(max(n, 0) for n in word_char_counts)
    spans: List[Tuple[float, float]] = []
    if total == 0:
        return [(np.nan, np.nan) for _ in word_char_counts]
    cur = 0.0
    for n in word_char_counts:
        frac = max(n, 0) / total
        spans.append((cur, cur + frac * duration))
        cur += frac * duration
    return spans


def fill_missing_spans(spans: List[Tuple[float, float]], duration: float) -> List[Tuple[float, float]]:
    """空词（归一化后为空串）继承前一个词的结束时刻，保证单调覆盖。"""
    out: List[Tuple[float, float]] = []
    prev_end = 0.0
    for i, (s, e) in enumerate(spans):
        if np.isnan(s) or np.isnan(e):
            nxt = next((spans[j] for j in range(i + 1, len(spans))
                        if not np.isnan(spans[j][0])), None)
            end = nxt[0] if nxt is not None else duration
            out.append((prev_end, max(prev_end, end)))
        else:
            out.append((s, e))
        prev_end = out[-1][1]
    return out


# ----------------------------------------------------------------- 重采样
def interp_frames(taus: np.ndarray, times: np.ndarray, feats: np.ndarray) -> np.ndarray:
    """在 τ 上对逐帧特征做线性插值（逐维），返回 (len(taus), D)。"""
    D = feats.shape[1]
    out = np.empty((len(taus), D), dtype=np.float64)
    for d in range(D):
        out[:, d] = np.interp(taus, times, feats[:, d])
    return out


def assign_text_positions(taus: np.ndarray, spans: List[Tuple[float, float]],
                          word_feats: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """把词级文本特征按 τ 分配到 50 个位置；无覆盖取时间最近的词，mask=1。"""
    pos = np.zeros((len(taus), C.TEXT_DIM), dtype=np.float32)
    mask = np.zeros(len(taus), dtype=bool)
    valid = [(i, s, e) for i, (s, e) in enumerate(spans)
             if not np.isnan(s) and i in word_feats]
    if not valid:
        return pos, mask
    for k, tau in enumerate(taus):
        hit = next((i for i, s, e in valid if s <= tau < e), None)
        if hit is None:
            hit = min(valid, key=lambda t: min(abs(tau - t[1]), abs(tau - t[2])))[0]
        pos[k] = word_feats[hit]
        mask[k] = True
    return pos, mask


# ----------------------------------------------------------------- 单样本主流程
def align_one(row: Dict[str, Any], model: Any, char_to_idx: Dict[str, int]) -> Dict[str, Any]:
    sid = row["id"]
    safe = sid.replace("$_$", "__")
    rec: Dict[str, Any] = {"id": sid, "status": "ok", "align_method": "ctc",
                           "n_frames_audio": -1, "n_frames_vision": -1,
                           "elapsed_sec": np.nan, "error": ""}
    t0 = time.time()
    try:
        au = load_npz(f"audio/{safe}.npz")
        vi = load_npz(f"vision/{safe}.npz")
        tx = load_npz(f"text/{safe}.npz")
        sig, sr = load_wav(sid)

        aud_feats, aud_times = au["feats"], au["times"].astype(np.float64)
        vis_feats, vis_times = vi["feats"], vi["times"].astype(np.float64)
        success = vi["success"]

        # 统一时间轴长度：取音频覆盖与视觉覆盖的较小者
        t_aud = len(sig) / sr
        t_vis = float(vis_times[-1]) if len(vis_times) else 0.0
        duration = float(min(t_aud, t_vis)) if t_vis > 0 else t_aud
        if duration <= 0:
            raise ValueError(f"有效时长为 0 (t_aud={t_aud}, t_vis={t_vis})")
        taus = (np.arange(C.MAX_POS) + 0.5) * duration / C.MAX_POS

        # ---- 第一级：CTC 词级对齐 ----
        align_words = [str(w) for w in tx["align_words"]]
        wp_feats, wp_idx = tx["wp_feats"], tx["wp_word_idx"]

        # wordpiece → 词级聚合（均值）
        word_feats: Dict[int, np.ndarray] = {}
        for wi in np.unique(wp_idx):
            sel = wp_idx == wi
            word_feats[int(wi)] = wp_feats[sel].mean(axis=0)

        targets: List[int] = []
        char_counts: List[int] = []
        for w in align_words:
            idxs = [char_to_idx[ch] for ch in w.upper() if ch in char_to_idx]
            char_counts.append(len(idxs))
            targets.extend(idxs)

        log_probs = compute_log_probs(sig, model)
        rec["n_frames_audio"] = int(log_probs.shape[0])
        path = viterbi_ctc(log_probs, targets)
        if path is None:
            rec["align_method"] = "uniform_fallback"
            spans = uniform_fallback_spans(char_counts, duration)
            logger.warning("[兜底] %s CTC 对齐失败，改用均匀分配", sid)
        else:
            spans = word_time_spans(path, char_counts)

        spans = fill_missing_spans(spans, duration)

        # ---- 第二级：统一 50 位置重采样 ----
        text_pos, text_mask = assign_text_positions(taus, spans, word_feats)
        audio_pos = interp_frames(taus, aud_times, aud_feats).astype(np.float32)
        vision_pos = interp_frames(taus, vis_times, vis_feats).astype(np.float32)

        # ---- 逐模态有效位置（τ 是否落在该模态实际覆盖范围内） ----
        aud_cov = taus < t_aud
        vis_cov = taus < max(t_vis, 1e-9)
        txt_cov = text_mask
        lengths = {
            "text_lengths": int(txt_cov.sum()),
            "audio_lengths": int(aud_cov.sum()),
            "vision_lengths": int(vis_cov.sum()),
        }
        L = int(min(txt_cov.sum(), aud_cov.sum(), vis_cov.sum()))

        # 有效长度以外的位置零填充 + 掩码置 0
        masks = {"text_masks": txt_cov.copy(), "audio_masks": aud_cov.copy(),
                 "vision_masks": vis_cov.copy()}
        for i in range(C.MAX_POS):
            for arr, key in ((text_pos, "text_masks"), (audio_pos, "audio_masks"),
                             (vision_pos, "vision_masks")):
                if not masks[key][i]:
                    arr[i] = 0.0

        # 视觉逐位置的检测成功率（标记人脸缺失区间）
        vis_success_pos = interp_frames(taus, vis_times, success.reshape(-1, 1).astype(np.float64))[:, 0]

        np.savez_compressed(
            C.WORK_DIR / "aligned" / f"{safe}.npz",
            text=text_pos, audio=audio_pos, vision=vision_pos,
            text_mask=masks["text_masks"], audio_mask=masks["audio_masks"],
            vision_mask=masks["vision_masks"],
            vision_success=vis_success_pos.astype(np.float32),
            taus=taus.astype(np.float32), duration=np.float32(duration),
            word_spans=np.array([[s if not np.isnan(s) else -1.0,
                                  e if not np.isnan(e) else -1.0] for s, e in spans],
                                dtype=np.float32),
            L=np.int32(L), **{k: np.int32(v) for k, v in lengths.items()},
        )
        rec.update(lengths)
        rec["L"] = L
        rec["duration_sec"] = round(duration, 4)
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        rec["status"] = "error"
        rec["error"] = f"{type(e).__name__}: {e}"
        logger.error("[失败] %s: %s", sid, rec["error"], exc_info=True)
    finally:
        rec["elapsed_sec"] = round(time.time() - t0, 3)
    return rec


def main() -> int:
    (C.WORK_DIR / "aligned").mkdir(parents=True, exist_ok=True)
    C.FEAT_DIR.mkdir(parents=True, exist_ok=True)
    if not C.WAV2VEC_DIR.exists():
        logger.error("wav2vec2 目录不存在: %s（请先运行 t1_fetch_models.py）", C.WAV2VEC_DIR)
        return 1

    import json

    from transformers import Wav2Vec2ForCTC

    vocab = json.loads((C.WAV2VEC_DIR / "vocab.json").read_text(encoding="utf-8"))
    char_to_idx = {ch: i for ch, i in vocab.items() if len(ch) == 1 and ch != "|"}
    char_to_idx[" "] = vocab["|"]
    model = Wav2Vec2ForCTC.from_pretrained(str(C.WAV2VEC_DIR)).eval()
    logger.info("wav2vec2-base-960h 加载完成；可对齐字符数=%d（空格映射到 '|'）", len(char_to_idx))

    man = pd.read_csv(C.OUT_DIR / "manifest.csv")
    records: List[Dict[str, Any]] = []
    t_all = time.time()
    for i, (_, row) in enumerate(man.iterrows(), 1):
        records.append(align_one(row.to_dict(), model, char_to_idx))
        if i % 20 == 0:
            logger.info("进度 %d/%d  已用 %.1fs", i, len(man), time.time() - t_all)

    st = pd.DataFrame(records)
    st.to_csv(C.TABLE_DIR / "t6_align_status.csv", index=False, encoding="utf-8-sig")
    ok = int((st["status"] == "ok").sum())
    logger.info("对齐完成 %d/%d，总耗时 %.1fs", ok, len(st), time.time() - t_all)
    if ok:
        s = st.loc[st["status"] == "ok"]
        fb = int((s["align_method"] != "ctc").sum())
        logger.info("CTC 对齐成功 %d 条，兜底 %d 条", ok - fb, fb)
        logger.info("有效长度 L: min=%d 中位=%.0f max=%d", s["L"].min(), s["L"].median(), s["L"].max())
    if ok < len(st):
        logger.error("失败样本:\n%s", st.loc[st["status"] != "ok", ["id", "error"]].to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
