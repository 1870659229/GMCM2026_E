"""Q2-T0 数据接口：统一加载附件2/3/4，提供 BERT 文本编码与口径校验。

关键口径（来自 t0_probe 实测，不猜测）：
  - 附件2 aligned_50.pkl：train/valid/test，字段 text(50,768,官方 BERT 特征)、
    text_bert(3,50) = [input_ids, attention_mask, token_type_ids]
  - 附件3 对齐版：单样本 pkl，字段仅 text_bert(1,3,50,float32)/audio(1,50,74)/vision(1,50,35)
  - 附件4 对齐版：单样本 pkl，字段 raw_text/audio(50,74)/vision(50,35)/text(50,768)/text_bert(3,50)/id
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


# ---------------------------------------------------------------- 附件2
def load_a2() -> Dict[str, Dict[str, Any]]:
    """加载附件2 aligned_50.pkl，返回 {'train'/'valid'/'test': split_dict}。"""
    with C.A2_ALIGNED.open("rb") as fh:
        data = pickle.load(fh)
    return data


def a2_split_to_arrays(split: Dict[str, Any]) -> Dict[str, Any]:
    """把附件2 单个 split 转为统一数组口径。

    返回：
      text  (N,50,768) f32 或 None —— 官方预计算 BERT 特征（冻结特征主干用）。
            云端精简版数据（`t12_make_lite_data.py` 裁剪）不含该字段，此时返回 None；
            t8 多模态联合微调不使用 text（text 侧由 BERT 对 text_bert 现场编码），故兼容。
      audio (N,50,74)  f32
      vision(N,50,35)  f32
      text_mask (N,50) bool —— text_bert 的 attention_mask
      cls   (N,)  int64  0/1/2；reg (N,) f32 ∈[-3,3]；ids (N,) list[str]
    """
    tb = np.asarray(split["text_bert"], dtype=np.int64)
    txt = split.get("text")
    return {
        "text": np.asarray(txt, dtype=np.float32) if txt is not None else None,
        "audio": np.asarray(split["audio"], dtype=np.float32),
        "vision": np.asarray(split["vision"], dtype=np.float32),
        "text_mask": tb[:, 1, :].astype(bool),
        "text_bert": tb,
        "cls": np.asarray(split["classification_labels"], dtype=np.int64),
        "reg": np.asarray(split["regression_labels"], dtype=np.float32),
        "ids": list(split["id"]),
    }


# ---------------------------------------------------------------- 附件3 / 附件4
def load_a3_aligned() -> List[Dict[str, Any]]:
    """加载附件3 对齐版 30 条，按文件名排序，返回逐样本 dict。

    每项：id(str 如 '01')、text_bert(3,50) int64、audio(50,74) f32、vision(50,35) f32
    """
    items: List[Dict[str, Any]] = []
    # glob 兼容两种命名：本机原名（附件3_01.pkl）与云端打包后的英文名（01.pkl）
    paths = sorted(C.A3_ALIGNED_DIR.glob("*.pkl"))
    for p in paths:
        with p.open("rb") as fh:
            obj = pickle.load(fh)
        t = obj["test"]
        items.append({
            "id": p.stem.replace("附件3_", ""),
            "text_bert": np.asarray(t["text_bert"], dtype=np.int64)[0],
            "audio": np.asarray(t["audio"], dtype=np.float32)[0],
            "vision": np.asarray(t["vision"], dtype=np.float32)[0],
        })
    return items


def load_a4_aligned() -> List[Dict[str, Any]]:
    """加载附件4 对齐版 20 条（Q3 用），逐样本 dict。"""
    items: List[Dict[str, Any]] = []
    for p in sorted(C.A4_ALIGNED_DIR.glob("*.pkl")):
        with p.open("rb") as fh:
            obj = pickle.load(fh)
        items.append({
            "id": str(obj["id"]),
            "raw_text": str(obj["raw_text"]),
            "text_bert": np.asarray(obj["text_bert"], dtype=np.int64),
            "text": np.asarray(obj["text"], dtype=np.float32),
            "audio": np.asarray(obj["audio"], dtype=np.float32),
            "vision": np.asarray(obj["vision"], dtype=np.float32),
        })
    return items


# ---------------------------------------------------------------- BERT 文本编码
def encode_text_bert(model: Any, text_bert: np.ndarray, batch_size: int = 64,
                     device: Optional[str] = None) -> np.ndarray:
    """把 text_bert (N,3,50) 送入 BERT 冻结前向，返回 (N,50,768) f32。

    device 缺省取 config.DEVICE（有 CUDA 用 GPU，否则 CPU）。
    """
    import torch

    dev = torch.device(device or C.DEVICE)
    model = model.to(dev)
    n = int(text_bert.shape[0])
    outs: List[np.ndarray] = []
    for i in range(0, n, batch_size):
        chunk = torch.as_tensor(text_bert[i:i + batch_size], dtype=torch.long, device=dev)
        with torch.no_grad():
            hidden = model(
                input_ids=chunk[:, 0],
                attention_mask=chunk[:, 1],
                token_type_ids=chunk[:, 2],
            ).last_hidden_state
        outs.append(hidden.detach().to("cpu").numpy().astype(np.float32))
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, C.MAX_POS, C.D_TEXT), np.float32)


def load_bert(device: Optional[str] = None) -> Tuple[Any, Any]:
    """加载本地 bert-base-uncased（魔搭渠道已下载），返回 (tokenizer, model)。"""
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(C.BERT_DIR), use_fast=True)
    model = AutoModel.from_pretrained(str(C.BERT_DIR)).eval().to(device or C.DEVICE)
    return tok, model


def verify_text_encoding(split: Dict[str, np.ndarray], model: Any, n: int = 32) -> Dict[str, Any]:
    """口径校验：BERT(text_bert) 与附件2 官方 text 逐位置 Pearson（Q2-T0 验收标准）。

    仅在 attention_mask=1 的有效位置上比较。
    """
    import pandas as pd

    tb = split["text_bert"][:n]
    ours = encode_text_bert(model, tb)
    official = split["text"][:n]
    mask = split["text_mask"][:n]
    pearsons: List[float] = []
    for i in range(n):
        m = mask[i]
        a = ours[i][m].reshape(-1)
        b = official[i][m].reshape(-1)
        if a.size < 2:
            continue
        pearsons.append(float(np.corrcoef(a, b)[0, 1]))
    arr = np.asarray(pearsons, dtype=np.float64)
    df = pd.DataFrame({"sample_idx": list(range(len(arr))), "pearson": arr})
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TEXT_VERIFY_CSV, index=False, encoding="utf-8-sig")
    return {
        "n_checked": int(arr.size),
        "pearson_mean": float(arr.mean()) if arr.size else float("nan"),
        "pearson_min": float(arr.min()) if arr.size else float("nan"),
        "csv": str(C.TEXT_VERIFY_CSV),
    }


def main() -> int:
    """独立运行：加载数据 + BERT 口径校验，打印结论。"""
    a2 = load_a2()
    tr = a2_split_to_arrays(a2["train"])
    va = a2_split_to_arrays(a2["valid"])
    a3 = load_a3_aligned()
    a4 = load_a4_aligned()
    print(f"[A2] train={tr['text'].shape} valid={va['text'].shape}")
    print(f"[A3] n={len(a3)}  sample0: audio={a3[0]['audio'].shape} vision={a3[0]['vision'].shape}")
    print(f"[A4] n={len(a4)}  sample0: text={a4[0]['text'].shape} text_bert={a4[0]['text_bert'].shape}")

    _, model = load_bert()
    res = verify_text_encoding(tr, model, n=32)
    print(f"[口径校验] BERT(text_bert) vs 官方 text，有效位置 Pearson: "
          f"mean={res['pearson_mean']:.6f} min={res['pearson_min']:.6f} (n={res['n_checked']})")
    print(f"[口径校验] 明细 → {res['csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())