"""Q3-T3 附件4 可解释预测：20 条样本的预测 + 解释卡（建模报告 §7.3）。

流程（每条样本）：
  1. 口径：模型输入用附件4 自带官方 `text`（与 Q2 训练口径一致）；
     证据定位用 `text_bert` 的 input_ids 解码回原始词（两者实测 Pearson=1.0 同源）。
  2. 归因：t2_attribution 输出模态级作用程度（门控 × 跨模态注意力质量）与
     时间级重要度（rollout × gradient）。
  3. 证据定位（题面硬性要求"可对应至原始文本片段/语音时段/视觉关键帧"）：
     - 文本：top-k token 位置 → input_ids 解码 → 原始词
     - 语音：位置 j → 时间段 [j·d/50, (j+1)·d/50)（d 为实测视频时长）
     - 视觉：位置 j → 帧号 round((j+0.5)·d/50·fps) → 从 mp4 抽关键帧
  4. 产出 q3_predictions_explanations.csv（20 行）与关键帧图片。

运行：python code/q3/t3_explain_a4.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402
import t1_missing as M  # noqa: E402
from t0_data import load_a4_aligned  # noqa: E402
from t2_attribution import Attributor, load_trunk, topk_positions  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("q3_explain")


# ---------------------------------------------------------------- 证据定位工具
def tokenizer_load() -> Any:
    """只加载分词器（不加载权重），用于 input_ids → 原始词解码。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(C.BERT_DIR), use_fast=True)


def decode_tokens(tok: Any, ids: np.ndarray, valid: np.ndarray) -> List[str]:
    """逐位置解码为词片段；`##` 前缀表示 BERT 子词续接。"""
    words: List[str] = []
    for i in np.where(valid)[0]:
        piece = tok.decode([int(ids[i])]).strip()
        words.append(piece if piece else "")
    return words


def audio_span(pos: int, duration: float) -> str:
    """位置 → 语音时间段字符串（50 位置等分实测时长）。"""
    step = duration / C.MAX_POS
    return f"{pos * step:.2f}-{(pos + 1) * step:.2f}s"


def vision_frame(pos: int, duration: float, fps: float) -> int:
    """位置 → 帧号（取位置中心时刻对应的帧）。"""
    t = (pos + 0.5) * duration / C.MAX_POS
    return int(round(t * fps))


def extract_frame(ffmpeg: str, video: Path, t: float, out: Path) -> bool:
    """用 ffmpeg 抽取指定时刻的一帧（失败不抛异常，交由调用方记录）。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{max(t, 0.0):.3f}", "-i", str(video),
         "-frames:v", "1", "-q:v", "3", str(out)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        logger.warning("抽帧失败 %s @%.2fs: %s", video.name, t, (proc.stderr or "")[:120])
        return False
    return out.exists() and out.stat().st_size > 0


def evidence_weights(importance: np.ndarray, positions: List[int]) -> List[float]:
    """把 top-k 位置的重要度归一化为"证据内相对权重"。"""
    w = np.asarray([importance[p] for p in positions], dtype=np.float64)
    total = float(w.sum())
    return [float(x / total) if total > 0 else 0.0 for x in w]


def concentration(importance: np.ndarray, valid: np.ndarray) -> float:
    """证据集中度 = 1 − 归一化熵（0 = 全序列均匀、无突出时刻；1 = 集中于单点）。"""
    p = np.asarray(importance, dtype=np.float64)[valid]
    if p.size == 0:
        return 0.0
    total = float(p.sum())
    if total <= 0:
        return 0.0
    p = p / total
    ent = -float((p * np.log(np.clip(p, 1e-12, None))).sum())
    return 1.0 - ent / float(np.log(max(p.size, 2)))


def mod_weight(mass: Dict[str, float]) -> Dict[str, float]:
    """模态作用程度：位置敏感度质量按模态归一化。"""
    total = sum(mass.values()) or 1.0
    return {m: mass[m] / total for m in C.MODALITIES}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """秩相关（不引入 scipy）：两种归因方法的一致性度量（§8 稳定性对比）。"""
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- 单样本解释
def explain_sample(item: Dict[str, Any], probe: Attributor, tok: Any,
                   meta: Dict[str, Any], ffmpeg: Optional[str]) -> Dict[str, Any]:
    """产出单条样本的预测 + 解释字段。"""
    audio = np.asarray(item["audio"], dtype=np.float32)
    vision = np.asarray(item["vision"], dtype=np.float32)
    tb = np.asarray(item["text_bert"], dtype=np.int64)
    masks = {"text": tb[1].astype(bool),
             "audio": M.signal_mask(audio[None])[0],
             "vision": M.signal_mask(vision[None])[0]}
    feats = {"text": np.asarray(item["text"], dtype=np.float32), "audio": audio, "vision": vision}
    res = probe.explain(feats, masks)

    contrib = mod_weight(res["modality_mass"])
    main_mod = max(contrib, key=contrib.get)

    duration = float(meta.get("duration_sec") or 0.0)
    fps = float(meta.get("fps") or 0.0)
    video = Path(C.A4_VIDEO_DIR) / str(meta.get("video_file") or "")

    row: Dict[str, Any] = {
        "id": item["id"],
        "raw_text": item["raw_text"],
        "pred_polarity": res["pred_polarity"],
        "pred_score": round(res["pred_score"], 4),
        "confidence": round(res["confidence"], 4),
        "main_modality": main_mod,
        "weight_text": round(contrib["text"], 4),
        "weight_audio": round(contrib["audio"], 4),
        "weight_vision": round(contrib["vision"], 4),
        "gate_text": round(res["gate"]["text"], 4),
        "gate_audio": round(res["gate"]["audio"], 4),
        "gate_vision": round(res["gate"]["vision"], 4),
        "contrib_text": round(contrib["text"], 4),
        "contrib_audio": round(contrib["audio"], 4),
        "contrib_vision": round(contrib["vision"], 4),
        "contrib_grad_text": round(res["contribution_grad"][0], 4),
        "contrib_grad_audio": round(res["contribution_grad"][1], 4),
        "contrib_grad_vision": round(res["contribution_grad"][2], 4),
        "spearman_text": round(spearman(res["importance"]["text"][masks["text"]],
                                        res["importance_grad"]["text"][masks["text"]]), 3),
        "spearman_audio": round(spearman(res["importance"]["audio"][masks["audio"]],
                                         res["importance_grad"]["audio"][masks["audio"]]), 3),
        "spearman_vision": round(spearman(res["importance"]["vision"][masks["vision"]],
                                          res["importance_grad"]["vision"][masks["vision"]]), 3),
        "conc_text": round(concentration(res["importance"]["text"], masks["text"]), 4),
        "conc_audio": round(concentration(res["importance"]["audio"], masks["audio"]), 4),
        "conc_vision": round(concentration(res["importance"]["vision"], masks["vision"]), 4),
        "n_valid_text": int(masks["text"].sum()),
        "n_valid_audio": int(masks["audio"].sum()),
        "n_valid_vision": int(masks["vision"].sum()),
        "duration_sec": round(duration, 3),
        "fps": round(fps, 3),
        "video_file": str(meta.get("video_file") or ""),
    }

    # ---- 文本证据 ----
    words = decode_tokens(tok, tb[0], masks["text"])
    vpos = list(np.where(masks["text"])[0])
    tpos = topk_positions(res["importance"]["text"], masks["text"], C.Q3_TOPK_TEXT)
    tw = evidence_weights(res["importance"]["text"], tpos)
    row["evidence_text"] = " | ".join(
        f"{words[vpos.index(p)] if p in vpos else '?'}#{p}({w:.2f})" for p, w in zip(tpos, tw))
    row["top_text_pos"] = ";".join(str(p) for p in tpos)

    # ---- 语音证据 ----
    apos = topk_positions(res["importance"]["audio"], masks["audio"], C.Q3_TOPK_TIME)
    aw = evidence_weights(res["importance"]["audio"], apos)
    row["evidence_audio"] = " | ".join(
        f"{audio_span(p, duration)}({w:.2f})" for p, w in zip(apos, aw)) or "音频整体缺失"
    row["top_audio_pos"] = ";".join(str(p) for p in apos)

    # ---- 视觉证据（含关键帧抽取） ----
    vtop = topk_positions(res["importance"]["vision"], masks["vision"], C.Q3_TOPK_TIME)
    vw = evidence_weights(res["importance"]["vision"], vtop)
    frames = [vision_frame(p, duration, fps) for p in vtop]
    row["evidence_vision"] = " | ".join(
        f"帧{f}({w:.2f})" for f, w in zip(frames, vw)) or "视觉整体缺失"
    row["top_vision_pos"] = ";".join(str(p) for p in vtop)
    row["top_vision_frames"] = ";".join(str(f) for f in frames)
    row["vision_fully_missing"] = bool(masks["vision"].sum() == 0)

    saved: List[str] = []
    if ffmpeg and video.exists() and duration > 0 and vtop:
        for rank, (p, f) in enumerate(zip(vtop, frames), start=1):
            t = (p + 0.5) * duration / C.MAX_POS
            outp = C.Q3_FRAME_DIR / f"{item['id']}_top{rank}.jpg"
            if extract_frame(ffmpeg, video, t, outp):
                saved.append(outp.name)
    row["keyframe_files"] = ";".join(saved)
    return row


# ---------------------------------------------------------------- 主流程
def main() -> int:
    C.Q3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    C.Q3_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(C.Q3_A4_VIDEO_META, dtype={"id": str})   # 保留 "01" 前导零
    meta = {str(row["id"]): row for row in meta_df.to_dict("records")}

    import imageio_ffmpeg

    ffmpeg: Optional[str] = imageio_ffmpeg.get_ffmpeg_exe()
    model = load_trunk()
    probe = Attributor(model)
    tok = tokenizer_load()
    items = load_a4_aligned()
    logger.info("附件4 样本 %d 条；主干 %s", len(items), C.FULL_CKPT.name)

    rows: List[Dict[str, Any]] = []
    try:
        for it in items:
            key = str(it["id"])
            rows.append(explain_sample(it, probe, tok, meta.get(key, {}), ffmpeg))
            logger.info("[%s] %s score=%+.3f conf=%.3f 主导模态=%s 权重 T=%.3f A=%.3f V=%.3f",
                        key, rows[-1]["pred_polarity"], rows[-1]["pred_score"],
                        rows[-1]["confidence"], rows[-1]["main_modality"],
                        rows[-1]["weight_text"], rows[-1]["weight_audio"],
                        rows[-1]["weight_vision"])
    finally:
        probe.close()

    df = pd.DataFrame(rows)
    df.to_csv(C.Q3_EXPLAIN_CSV, index=False, encoding="utf-8-sig")
    summary = {
        "n": int(len(df)),
        "pred_distribution": df["pred_polarity"].value_counts().to_dict(),
        "main_modality_distribution": df["main_modality"].value_counts().to_dict(),
        "mean_weight": {m: float(df[f"weight_{m}"].mean()) for m in C.MODALITIES},
        "mean_gate": {m: float(df[f"gate_{m}"].mean()) for m in C.MODALITIES},
        "mean_contribution": {m: float(df[f"contrib_{m}"].mean()) for m in C.MODALITIES},
        "mean_concentration": {m: float(df[f"conc_{m}"].mean()) for m in C.MODALITIES},
        "vision_fully_missing_n": int(df["vision_fully_missing"].sum()),
        "keyframes_saved": int(sum(len([s for s in str(v).split(";") if s])
                                   for v in df["keyframe_files"])),
    }
    (C.Q3_OUT_DIR / "q3_explain_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("解释卡 → %s", C.Q3_EXPLAIN_CSV)
    logger.info("汇总：%s", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
