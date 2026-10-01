"""Q1-T7：合并全量特征文件 + 与附件2 官方特征交叉验证。

合并产物（题面"全量原始特征文件随附件提交"）：
  output/q1/features/q1_features.pkl   主文件（三模态统一 50 时间位置）
  output/q1/features/q1_features.npz   压缩提交版

交叉验证分两条独立证据链（2026-09-23 实测校准）：

  A. 文本编码同源性（强证据）
     实测发现：附件2 的 text(50,768) 是 bert-base-uncased 的 last_hidden_state，
     但其位置语义是 **token 顺序**（audio/vision 才是时间轴），且填充位置亦为完整
     BERT 输出而非零。因此改用：用附件2 自带 text_bert 走本管线 BERT，
     与官方 text 逐位置比对 —— 预期 Pearson≈1，证明编码管线同源。
     输出 tables/text_encoding_verification.csv

  B. 时序结构一致性（弱证据，工具不同）
     本管线 audio=eGeMAPS(25+Δ)、vision=OpenFace AU；附件2 audio=COVAREP(74)、
     vision=FACET(35)。工具不同故不做逐维比较，改用与维度无关的
     RSA（位置间距离矩阵的 Spearman 相关）。
     输出 tables/cross_validation.csv
"""

from __future__ import annotations

import json
import logging
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t7_merge_crossval")

CLEAN_RE = re.compile(r"[^a-z0-9 ]+")

# 同源判定阈值（2026-09-24 修正：子串判据 → token Jaccard + 最小词数双阈值）
LOOSE_JACCARD_MIN = 0.9   # 宽松集相似阈值
LOOSE_MIN_TOKENS = 3      # 参与相似匹配的最小词数（防 'M'/'Hi' 类超短转写假阳性）


def norm_text(s: Any) -> str:
    return re.sub(r"\s+", " ", CLEAN_RE.sub(" ", str(s).lower())).strip()


# --------------------------------------------------------------- 合并
def merge_features(man: pd.DataFrame) -> Dict[str, Any]:
    n = len(man)
    text = np.zeros((n, C.MAX_POS, C.TEXT_DIM), dtype=np.float32)
    audio = np.zeros((n, C.MAX_POS, C.AUDIO_DIM), dtype=np.float32)
    vision = np.zeros((n, C.MAX_POS, C.VISION_DIM), dtype=np.float32)
    tm = np.zeros((n, C.MAX_POS), dtype=bool)
    am = np.zeros((n, C.MAX_POS), dtype=bool)
    vm = np.zeros((n, C.MAX_POS), dtype=bool)
    vs = np.zeros((n, C.MAX_POS), dtype=np.float32)
    taus = np.zeros((n, C.MAX_POS), dtype=np.float32)
    lengths = {k: np.zeros(n, dtype=np.int32) for k in
               ("text_lengths", "audio_lengths", "vision_lengths")}
    durations = np.zeros(n, dtype=np.float32)

    for j, sid in enumerate(man["id"].tolist()):
        safe = sid.replace("$_$", "__")
        with np.load(C.WORK_DIR / "aligned" / f"{safe}.npz", allow_pickle=True) as z:
            text[j] = z["text"]
            audio[j] = z["audio"]
            vision[j] = z["vision"]
            tm[j] = z["text_mask"]
            am[j] = z["audio_mask"]
            vm[j] = z["vision_mask"]
            vs[j] = z["vision_success"]
            taus[j] = z["taus"]
            durations[j] = float(z["duration"])
            for k in lengths:
                lengths[k][j] = int(z[k])
    return {
        "id": man["id"].tolist(),
        "text": text, "audio": audio, "vision": vision,
        "text_masks": tm, "audio_masks": am, "vision_masks": vm,
        "vision_success": vs, "position_times": taus, "duration_sec": durations,
        **lengths,
        "regression_labels": man["label"].to_numpy(dtype=np.float32),
        "classification_labels": np.array(
            [{"Negative": 0, "Neutral": 1, "Positive": 2}[a] for a in man["annotation"]],
            dtype=np.int64),
        "annotations": man["annotation"].tolist(),
        "raw_text": man["text"].tolist(),
        "meta": {
            "tool_versions": C.TOOL_VERSIONS,
            "process_rules": C.PROCESS_RULES,
            "shapes": {"text": list(text.shape), "audio": list(audio.shape),
                       "vision": list(vision.shape)},
            "align_rule": ("τ_i=(i+0.5)/50·T_s 等分位置中心采样；"
                           "文本按 CTC 词区间归属（无覆盖取最近词）；音视频线性插值"),
            "note_org": ("本文件三模态均为统一时间轴组织；"
                         "附件2 的 text 为 token 顺序组织，两者不可逐位置直接比较"),
        },
    }


# --------------------------------------------------------------- 同源判定
def match_closure(man: pd.DataFrame, a2: pd.DataFrame) -> Tuple[Dict[str, int], Dict[str, int]]:
    """同源判定：strict = 归一化文本完全相等；loose = token Jaccard >= 阈值。

    2026-09-24 修正：原 loose 判据用子串包含（k in t or t in k），
    而附件2 存在 'M' / 'Hi' 等超短转写，会把几十条互不相关的样本匹配到同一条
    （实测原 94 条中 76 条为假阳性，污染后续 RSA 统计）。
    改用 token Jaccard + 最小词数双阈值，并要求两侧词数均 >= LOOSE_MIN_TOKENS。
    """
    a2n = a2["text"].map(norm_text)
    strict_map: Dict[str, int] = {}
    loose_map: Dict[str, int] = {}

    exact_index: Dict[str, List[int]] = {}
    for idx, t in a2n.items():
        if t:
            exact_index.setdefault(t, []).append(int(idx))
    a2_tokens: List[Tuple[int, Set[str]]] = [
        (int(idx), set(t.split())) for idx, t in a2n.items() if t
    ]

    for sid, t in zip(man["id"], man["text"].map(norm_text)):
        if t in exact_index:                       # strict：完全相等（唯一命中）
            strict_map[sid] = exact_index[t][0]
            loose_map[sid] = exact_index[t][0]
            continue
        qt = set(t.split())
        if len(qt) < LOOSE_MIN_TOKENS:             # 过短文本不参与相似匹配
            continue
        best_i, best_j = -1, 0.0
        for idx, ts in a2_tokens:
            if len(ts) < LOOSE_MIN_TOKENS:
                continue
            j = len(qt & ts) / len(qt | ts)
            if j > best_j:
                best_j, best_i = j, idx
        if best_j >= LOOSE_JACCARD_MIN:
            loose_map[sid] = best_i
    return strict_map, loose_map


# --------------------------------------------------------------- 度量
def rsa_spearman(a: np.ndarray, b: np.ndarray) -> float:
    """位置间距离矩阵的 Spearman 相关（与特征维度无关）。"""
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr

    if a.shape[0] < 3 or b.shape[0] < 3:
        return float("nan")
    with np.errstate(invalid="ignore"):
        r = spearmanr(pdist(a), pdist(b)).statistic
    return float(r) if np.isfinite(r) else float("nan")


def index_a2_by_id(d2: Dict[str, Any]) -> Dict[str, Tuple[str, int]]:
    out: Dict[str, Tuple[str, int]] = {}
    for split in ("train", "valid", "test"):
        if split not in d2:
            continue
        for j, sid in enumerate(d2[split]["id"]):
            out[str(sid)] = (split, j)
    return out


# --------------------------------------------- A. 文本编码同源性（强证据）
def verify_text_encoding(a2: pd.DataFrame, index_by_id: Dict[str, Tuple[str, int]],
                         strict_map: Dict[str, int], d2: Dict[str, Any]) -> pd.DataFrame:
    import torch
    from scipy.stats import pearsonr
    from transformers import AutoModel

    model = AutoModel.from_pretrained(str(C.BERT_DIR)).eval()
    rows: List[Dict[str, Any]] = []
    for sid, row_idx in strict_map.items():
        a2_id = a2.loc[row_idx, "_id"]
        if a2_id not in index_by_id:
            continue
        split, j = index_by_id[a2_id]
        tb = np.asarray(d2[split]["text_bert"][j], dtype=np.int64)
        theirs = np.asarray(d2[split]["text"][j], dtype=np.float64)
        t = torch.tensor(tb, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            ours = model(input_ids=t[:, 0], attention_mask=t[:, 1],
                         token_type_ids=t[:, 2]).last_hidden_state[0].numpy().astype(np.float64)
        cors: List[float] = []
        for i in range(ours.shape[0]):
            if np.std(ours[i]) < 1e-9 or np.std(theirs[i]) < 1e-9:
                cors.append(float("nan"))
                continue
            cors.append(float(pearsonr(ours[i], theirs[i]).statistic))
        valid = int(tb[1].sum())
        rows.append({
            "id": sid, "a2_id": a2_id, "split": split, "n_valid_tokens": valid,
            "pearson_median_all50": float(np.nanmedian(cors)),
            "pearson_median_valid": float(np.nanmedian(cors[:valid])),
            "pearson_min_valid": float(np.nanmin(cors[:valid])),
        })
    df = pd.DataFrame(rows)
    if len(df):
        logger.info("[A] 文本编码同源性验证 n=%d: 有效 token 内 Pearson 中位=%.4f（最小=%.4f）",
                    len(df), df["pearson_median_valid"].median(),
                    df["pearson_min_valid"].min())
    return df


# --------------------------------------------- B. 时序结构一致性（弱证据）
def cross_validate_structural(man: pd.DataFrame, feats: Dict[str, Any], a2: pd.DataFrame,
                              loose_map: Dict[str, int],
                              strict_map: Dict[str, int],
                              index_by_id: Dict[str, Tuple[str, int]],
                              d2: Dict[str, Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for k, sid in enumerate(man["id"]):
        if sid not in loose_map:
            rows.append({"id": sid, "match": "none"})
            continue
        a2_id = a2.loc[loose_map[sid], "_id"]
        if a2_id not in index_by_id:
            rows.append({"id": sid, "match": "text_only", "a2_id": a2_id})
            continue
        split, j = index_by_id[a2_id]
        rec: Dict[str, Any] = {"id": sid, "a2_id": a2_id, "split": split,
                              "match": "strict" if sid in strict_map else "loose"}
        for mod in ("audio", "vision"):
            ours = np.asarray(feats[mod][k], dtype=np.float64)
            theirs = np.asarray(d2[split][mod][j], dtype=np.float64)
            rec[f"rsa_{mod}"] = rsa_spearman(ours, theirs)
            rec[f"{mod}_zero_ours"] = int(np.all(np.isclose(ours, 0.0), axis=-1).sum())
            rec[f"{mod}_zero_theirs"] = int(np.all(np.isclose(theirs, 0.0), axis=-1).sum())
            rec[f"{mod}_dim_ours"] = ours.shape[1]
            rec[f"{mod}_dim_theirs"] = theirs.shape[1]
        rec["vis_success_mean"] = float(np.mean(feats["vision_success"][k]))
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> int:
    C.FEAT_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(C.OUT_DIR / "manifest.csv")

    feats = merge_features(man)
    pkl_path = C.FEAT_DIR / "q1_features.pkl"
    with pkl_path.open("wb") as fh:
        pickle.dump(feats, fh, protocol=4)
    npz_path = C.FEAT_DIR / "q1_features.npz"
    # 除 ndarray 外，另存「样本编号」与「元信息」：题面(一)2 要求
    #   "样本编号、模态文件与输出特征是否一一对应" ⇒ id 必须随特征文件走，
    #   不能只靠外挂 manifest.csv 的行序。二者存为定长字符串数组，读取无需 allow_pickle。
    _ids = [str(s) for s in feats["id"]]
    _id_arr = np.asarray(_ids, dtype=f"<U{max(len(s) for s in _ids)}")
    _meta_arr = np.asarray(json.dumps(feats["meta"], ensure_ascii=False))
    np.savez_compressed(npz_path, id=_id_arr, meta=_meta_arr,
                        **{k: v for k, v in feats.items()
                           if isinstance(v, np.ndarray)})
    logger.info("特征文件已保存: %s (%.1f MB) / %s (%.1f MB)",
                pkl_path.name, pkl_path.stat().st_size / 1e6,
                npz_path.name, npz_path.stat().st_size / 1e6)
    for mod in ("text", "audio", "vision"):
        arr = feats[mod]
        logger.info("  %s: shape=%s  NaN=%d  全零位置占比=%.1f%%", mod, arr.shape,
                    int(np.isnan(arr).sum()),
                    100 * float(np.all(np.isclose(arr, 0.0), axis=-1).mean()))

    a2 = pd.read_excel(C.A2_LABEL)
    a2["_id"] = a2["video_id"].astype(str) + "$_$" + a2["clip_id"].astype(str)
    strict_map, loose_map = match_closure(man, a2)
    logger.info("同源判定: strict=%d/100  loose=%d/100", len(strict_map), len(loose_map))

    logger.info("加载附件2 aligned_50.pkl ...")
    with C.A2_ALIGNED.open("rb") as fh:
        d2 = pickle.load(fh)
    index_by_id = index_a2_by_id(d2)

    text_v = verify_text_encoding(a2, index_by_id, strict_map, d2)
    text_v.to_csv(C.TABLE_DIR / "text_encoding_verification.csv",
                  index=False, encoding="utf-8-sig")

    cv = cross_validate_structural(man, feats, a2, loose_map, strict_map, index_by_id, d2)
    cv.to_csv(C.TABLE_DIR / "cross_validation.csv", index=False, encoding="utf-8-sig")
    matched = cv.loc[cv["match"] != "none"]
    logger.info("[B] 时序结构一致性（RSA）n=%d", len(matched))
    for col in ("rsa_audio", "rsa_vision"):
        s = matched[col].dropna()
        if len(s):
            logger.info("  %-10s 中位=%.4f  正比例=%.1f%%", col, s.median(),
                        100 * float((s > 0).mean()))
    sub = matched.loc[matched["match"] == "strict"]
    if len(sub):
        logger.info("  仅 strict 子集 n=%d: rsa_audio=%.4f rsa_vision=%.4f", len(sub),
                    sub["rsa_audio"].median(), sub["rsa_vision"].median())
    del d2
    return 0


if __name__ == "__main__":
    sys.exit(main())
