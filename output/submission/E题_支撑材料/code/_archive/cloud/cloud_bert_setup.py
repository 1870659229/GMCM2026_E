"""云端拉取 BERT 权重（魔搭社区镜像），供 t8 文本塔微调使用。

**为什么在云端下而不随包上传**：本机上行实测仅 0.33 MB/s（2.6 Mbps），
420 MB 的 BERT 要传约 21 分钟；云端可直连魔搭，且只拉 5 个必需文件
（跳过 onnx / tf / flax 等冗余格式，省约 750 MB）。

与 `code/q1/t1_fetch_models.py` 同一模型 ID 与文件清单，保证与本机权重一致。

运行（云端）：python /root/gmcm/cloud_bert_setup.py
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fetch_bert")

MODEL_ID = "google-bert/bert-base-uncased"
FILES = ("config.json", "vocab.txt", "tokenizer_config.json", "tokenizer.json",
         "pytorch_model.bin")
DEFAULT_DST = "/root/gmcm/models/bert-base-uncased"
DEFAULT_CACHE = "/root/gmcm/_ms_cache"


def main() -> int:
    dst = Path(os.environ.get("GMCM_BERT", DEFAULT_DST))
    cache = Path(os.environ.get("GMCM_MS_CACHE", DEFAULT_CACHE))
    dst.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    from modelscope.hub.file_download import model_file_download

    failures = 0
    for name in FILES:
        target = dst / name
        if target.is_file() and target.stat().st_size > 0:
            logger.info("[跳过] %s 已存在（%.1f MB）", name, target.stat().st_size / 1e6)
            continue
        logger.info("[下载] %s ...", name)
        try:
            src = model_file_download(model_id=MODEL_ID, file_path=name, cache_dir=str(cache))
        except (OSError, ValueError, KeyError):
            logger.exception("[失败] %s", name)
            failures += 1
            continue
        shutil.copy2(src, target)
        logger.info("[完成] %s（%.1f MB）", name, target.stat().st_size / 1e6)
    if failures:
        logger.error("%d 个文件下载失败", failures)
        return 1
    logger.info("BERT 权重就绪：%s", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
