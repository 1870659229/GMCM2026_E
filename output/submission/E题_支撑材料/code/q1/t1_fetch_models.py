"""Q1-T1：从魔搭社区获取预训练模型（可重入、逐文件校验）。

下载项：
  - bert-base-uncased      → 文本模态 768 维特征（冻结前向）
  - wav2vec2-base-960h     → 词级 CTC 强制对齐（字符级声学模型）

设计要点：
  - 只拉必需文件，避免下载 onnx/tf/flax 等冗余格式（可省 ~750 MB）
  - 逐文件下载 + 大小校验，中断后重跑自动续传（modelscope file_download 支持）
  - 失败抛具体异常并记录，不静默吞错
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t1_fetch_models")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

MODELS_DIR = C.MODELS_DIR        # 默认 <GMCM_ROOT>/models，可用环境变量 GMCM_MODELS 覆盖
MIRROR_CACHE = MODELS_DIR / "_ms_cache"

# model_id -> (本地目标目录名, 必需文件列表)
MODEL_SPECS: Dict[str, tuple] = {
    "google-bert/bert-base-uncased": (
        "bert-base-uncased",
        ["config.json", "vocab.txt", "tokenizer_config.json", "tokenizer.json", "pytorch_model.bin"],
    ),
    "AI-ModelScope/wav2vec2-base-960h": (
        "wav2vec2-base-960h",
        ["config.json", "preprocessor_config.json", "pytorch_model.bin", "vocab.json"],
    ),
}


def human(n_bytes: int) -> str:
    return f"{n_bytes / 1e6:.1f} MB"


def fetch_one(model_id: str, target_name: str, files: List[str]) -> bool:
    """下载单个模型的必需文件到独立目录，返回是否全部就绪。"""
    from modelscope.hub.file_download import model_file_download

    target = MODELS_DIR / target_name
    target.mkdir(parents=True, exist_ok=True)
    ok = True
    for fname in files:
        dest = target / fname
        if dest.exists() and dest.stat().st_size > 0:
            logger.info("[跳过] %s/%s 已存在 (%s)", target_name, fname, human(dest.stat().st_size))
            continue
        logger.info("[下载] %s/%s ...", model_id, fname)
        try:
            src = model_file_download(model_id=model_id, file_path=fname, cache_dir=str(MIRROR_CACHE))
        except (OSError, ValueError, KeyError) as e:
            logger.error("[失败] %s/%s: %s: %s", model_id, fname, type(e).__name__, e, exc_info=True)
            ok = False
            continue
        src_p = Path(src)
        if not src_p.exists() or src_p.stat().st_size == 0:
            logger.error("[失败] %s/%s 下载结果为空", model_id, fname)
            ok = False
            continue
        shutil.copy2(src_p, dest)
        logger.info("[完成] %s -> %s (%s)", fname, dest, human(dest.stat().st_size))
    return ok


def verify() -> int:
    """校验两个模型能否被 transformers 正常加载。"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    failures = 0
    for target_name in ("bert-base-uncased", "wav2vec2-base-960h"):
        path = MODELS_DIR / target_name
        if not path.exists():
            logger.error("[校验] %s 目录不存在", target_name)
            failures += 1
            continue
        try:
            tok = AutoTokenizer.from_pretrained(str(path))
            model = AutoModel.from_pretrained(str(path)).eval()
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            with torch.no_grad():
                if target_name.startswith("bert"):
                    enc = tok(["I love this movie"], return_tensors="pt",
                              max_length=50, truncation=True, padding="max_length")
                    out = model(**enc).last_hidden_state
                    shape = tuple(out.shape)
                else:
                    sig = torch.zeros(1, 16000)
                    shape = tuple(model(sig).last_hidden_state.shape)
            logger.info("[校验] %s OK  params=%.1fM  output=%s", target_name, n_params, shape)
        except (OSError, ValueError, RuntimeError) as e:
            logger.error("[校验] %s 加载失败: %s: %s", target_name, type(e).__name__, e, exc_info=True)
            failures += 1
    return failures


def main() -> int:
    logger.info("目标目录: %s", MODELS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cache_root = MODELS_DIR / "models"          # 历史遗留的魔搭缓存
    if cache_root.exists():
        logger.info("清理历史缓存: %s", cache_root)
        shutil.rmtree(cache_root, ignore_errors=True)
    hf_residue = MODELS_DIR / "models--bert-base-uncased"
    if hf_residue.exists():
        logger.info("清理 HF 空壳目录: %s", hf_residue)
        shutil.rmtree(hf_residue, ignore_errors=True)

    all_ok = True
    for model_id, (target_name, files) in MODEL_SPECS.items():
        if not fetch_one(model_id, target_name, files):
            all_ok = False

    failures = verify()
    if failures or not all_ok:
        logger.error("存在未就绪项：download_ok=%s verify_failures=%d", all_ok, failures)
        return 1
    logger.info("全部模型就绪并通过加载校验")
    return 0


if __name__ == "__main__":
    sys.exit(main())
