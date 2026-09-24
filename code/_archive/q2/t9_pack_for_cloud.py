"""Q2/Q3 云端上传包制作：把附件2/3/4 + BERT 权重 + 代码打成单个 tar.gz。

包内路径全为 ASCII，规避 Windows→Linux 传输时的中文文件名编码问题；
同时附带 env.sh（环境变量）与 setup_cloud.sh（云端依赖安装）。

用法：
  python t9_pack_for_cloud.py            # 含 BERT（约 1.5 GB 原始）
  python t9_pack_for_cloud.py --no-bert  # 不含 BERT（约 1.05 GB 原始）
  python t9_pack_for_cloud.py --out D:/q2_cloud.tar.gz

上传（在本地执行，替换为控制台复制的登录信息）：
  scp -P <SSH端口> output/q2/cloud/q2_cloud.tar.gz root@i-1.gpushare.com:/root/
云端解包：
  mkdir -p ~/gmcm && tar -xzf ~/q2_cloud.tar.gz -C ~/gmcm
  cd ~/gmcm && source env.sh && bash setup_cloud.sh
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("t9_pack")

ENV_SH = """#!/usr/bin/env bash
# 云端环境变量：source env.sh 后再运行 code/q2 下的脚本
export GMCM_ROOT="$HOME/gmcm"
export GMCM_A2="$HOME/gmcm/data/a2_aligned_50.pkl"
export GMCM_A3="$HOME/gmcm/data/a3"
export GMCM_A4="$HOME/gmcm/data/a4"
export GMCM_BERT="$HOME/gmcm/models/bert-base-uncased"
export GMCM_OUT="$HOME/gmcm/output/q2"
"""

SETUP_SH = """#!/usr/bin/env bash
# 云端依赖安装 + 自检（首次创建实例后执行一次）
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

# 恒源云官方 PyTorch 镜像自带 torch+cu12x，重装会白下 2.5 GB 且把 CUDA 版本降级，
# 因此只在确实缺失时才安装（裸镜像兜底）。
echo "[1/3] 检查预装 PyTorch"
if python -c "import torch" >/dev/null 2>&1; then
  echo "  镜像已自带 torch，跳过安装（避免覆盖镜像的 CUDA 版本）"
else
  echo "  未检测到 torch，安装 CUDA 12.1 版"
  pip install -q torch --index-url https://download.pytorch.org/whl/cu121
fi
echo "[2/3] 安装其余依赖"
pip install -q numpy pandas transformers
echo "[3/3] GPU 自检"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo
echo "可选自检（约 1 分钟）："
echo "  python code/q2/t0_data.py"
echo "Q2 主干（冻特征，GPU 约 10 分钟）："
echo "  python code/q2/t5_full.py"
echo "Q2 多模态联合微调（三模态+微调 BERT，GPU 1~2 小时）："
echo "  python code/q2/t8_finetune_mm.py"
"""

LITE_NAME = "a2_lite.pkl"


def collect(with_bert: bool) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """收集待打包文件，返回 ([(本地路径, 包内路径)], 缺失项说明)。

    附件2 默认使用 `t12_make_lite_data.py` 生成的精简版：去掉 t8 用不到的 `text`
    字段、并把 audio/vision 由 float64 落为 float32，体积从 948 MB 降到约 137 MB
    （本机上行实测 0.33 MB/s，这一项直接省掉 40 分钟上传）。未生成时回落到完整版。
    BERT 权重默认**不打进包**，由云端 `cloud_bert_setup.py` 从魔搭自行下载（再省 420 MB）。
    """
    lite = C.OUT_DIR / "cloud" / LITE_NAME
    if lite.is_file():
        items: List[Tuple[Path, str]] = [(lite, "data/a2_aligned_50.pkl")]
        logger.info("附件2 使用精简版 %s（%.1f MB）", lite.name, lite.stat().st_size / 1048576)
    else:
        items = [(C.A2_ALIGNED, "data/a2_aligned_50.pkl")]
        logger.warning("未找到精简版 %s，回落到完整版（约 948 MB，上传会很慢）", lite)
    missing: List[str] = []

    a3 = sorted(C.A3_ALIGNED_DIR.glob("附件3_*.pkl"))
    if not a3:
        missing.append(f"附件3 对齐版 pkl（{C.A3_ALIGNED_DIR}）")
    for p in a3:
        items.append((p, f"data/a3/{p.stem.replace('附件3_', '')}.pkl"))

    a4 = sorted(C.A4_ALIGNED_DIR.glob("*.pkl"))
    if not a4:
        missing.append(f"附件4 对齐版 pkl（{C.A4_ALIGNED_DIR}）")
    for p in a4:
        items.append((p, f"data/a4/{p.name}"))
    videos = sorted((C.A4_ALIGNED_DIR / "videos").glob("*.mp4"))
    if not videos:
        missing.append(f"附件4 视频（{C.A4_ALIGNED_DIR / 'videos'}）")
    for p in videos:
        items.append((p, f"data/a4/videos/{p.name}"))

    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        items.append((p, f"code/q2/{p.name}"))

    # Q3 脚本（归因模块 / 解释卡 / 扰动验证），供微调主干后重跑归因用
    q3_dir = Path(__file__).resolve().parent.parent / "q3"
    q3_files = sorted(q3_dir.glob("*.py"))
    if not q3_files:
        missing.append(f"Q3 脚本（{q3_dir}）")
    for p in q3_files:
        items.append((p, f"code/q3/{p.name}"))

    # 云端 BERT 拉取脚本（默认不打包 BERT 权重，由它在云端从魔搭下载）
    helper = Path(__file__).resolve().parent.parent / "cloud_bert_setup.py"
    if helper.is_file():
        items.append((helper, "cloud_bert_setup.py"))
    else:
        missing.append(f"BERT 拉取脚本（{helper}）")

    if with_bert:
        bert_files = [p for p in sorted(C.BERT_DIR.rglob("*")) if p.is_file()]
        if not bert_files:
            missing.append(f"BERT 权重（{C.BERT_DIR}）")
        for p in bert_files:
            items.append((p, f"models/bert-base-uncased/{p.relative_to(C.BERT_DIR).as_posix()}"))

    absent = [str(src) for src, _ in items if not src.is_file()]
    missing.extend(absent)
    return items, missing


def _add_text(tf: tarfile.TarFile, name: str, text: str) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    tf.addfile(info, io.BytesIO(data))


def main() -> int:
    ap = argparse.ArgumentParser(description="制作 Q2/Q3 云端上传包")
    ap.add_argument("--with-bert", action="store_true",
                    help="把 BERT 权重也打进包（默认不打，云端由 cloud_bert_setup.py 下载）")
    ap.add_argument("--out", default=None, help="输出 tar.gz 路径（默认 output/q2/cloud/q2_cloud.tar.gz）")
    ap.add_argument("--dry-run", action="store_true", help="只列出打包清单，不实际压缩")
    args = ap.parse_args()

    with_bert = args.with_bert
    out = Path(args.out) if args.out else C.OUT_DIR / "cloud" / "q2_cloud.tar.gz"
    out.parent.mkdir(parents=True, exist_ok=True)

    items, missing = collect(with_bert=with_bert)
    if missing:
        logger.error("缺少 %d 项，请先确认数据/权重就位：", len(missing))
        for m in missing[:5]:
            logger.error("  - %s", m)
        return 1

    total = sum(src.stat().st_size for src, _ in items)
    logger.info("打包 %d 个文件，原始体积 %.1f MB（含 BERT: %s）", len(items), total / 1048576, with_bert)

    if args.dry_run:
        for src, arc in items:
            if src.stat().st_size > 1048576:
                logger.info("  %10.1f MB  %s", src.stat().st_size / 1048576, arc)
        logger.info("清单合计 %d 个文件 %.1f MB（dry-run，未压缩）", len(items), total / 1048576)
        return 0

    t0 = time.time()
    with tarfile.open(out, "w:gz", compresslevel=6) as tf:
        for src, arc in items:
            tf.add(src, arcname=arc)
        _add_text(tf, "env.sh", ENV_SH)
        _add_text(tf, "setup_cloud.sh", SETUP_SH)

    size = out.stat().st_size
    logger.info("完成 → %s（%.1f MB，压缩率 %.0f%%，用时 %.0fs）",
                out, size / 1048576, 100 * size / max(total, 1), time.time() - t0)
    logger.info("下一步：scp -P <SSH端口> \"%s\" root@i-1.gpushare.com:/root/", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
