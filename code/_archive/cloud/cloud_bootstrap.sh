#!/usr/bin/env bash
# 云端一键准备：解包 → 环境变量 → 自检
# 调用方式（本机）：python code/cloud_ssh.py exec "bash /root/gmcm/cloud_bootstrap.sh"
#
# 之所以做成脚本文件而非内联命令：Windows PowerShell 在把含双引号的多行命令
# 传给原生 python.exe 时会重新分词，导致 argparse 收到的参数被拆碎。

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"

echo "==== [1] 解包 ===="
if [ -f q2_cloud.tar.gz ]; then
  tar -xzf q2_cloud.tar.gz
  echo "解包完成"
else
  echo "未找到 q2_cloud.tar.gz（可能已解包过）"
fi

echo "==== [2] 目录规模 ===="
du -sh "$ROOT"
ls "$ROOT"

echo "==== [3] 环境变量 ===="
# shellcheck disable=SC1091
source ./env.sh
echo "GMCM_ROOT = $GMCM_ROOT"
echo "GMCM_A2   = $GMCM_A2"
echo "GMCM_BERT = $GMCM_BERT"

echo "==== [4] 数据文件 ===="
ls -lh data/ | head -6
echo "---- 附件3 ----"
ls data/a3 | head -4
echo "（共 $(ls data/a3 | wc -l) 个）"

echo "==== [5] BERT 权重 ===="
ls -lh "$GMCM_BERT"

echo "==== [6] GPU 与依赖 ===="
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
import numpy, pandas, transformers
print("numpy", numpy.__version__, "| pandas", pandas.__version__,
      "| transformers", transformers.__version__)
PY

echo "==== [7] 精简数据加载自检 ===="
python - <<'PY'
import sys
sys.path.insert(0, "code/q2")
import config as C
import t0_data as D

a2 = D.load_a2()
tr = D.a2_split_to_arrays(a2["train"])
va = D.a2_split_to_arrays(a2["valid"])
print("train audio", tr["audio"].shape, tr["audio"].dtype,
      "| vision", tr["vision"].shape, "| text_bert", tr["text_bert"].shape)
print("valid audio", va["audio"].shape, "| text is None:", tr["text"] is None)
print("cls", tr["cls"].shape, "| reg", tr["reg"].shape)
print("DEVICE =", C.DEVICE)
PY

echo "==== 自检结束 ===="
