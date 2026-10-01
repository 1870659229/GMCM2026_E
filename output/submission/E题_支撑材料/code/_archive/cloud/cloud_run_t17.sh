#!/usr/bin/env bash
# Q2-T17 变体 × 种子 批量实验（云端 GPU，**并行调度**）。
#
# 为什么要并行：单 run 只占 3.1 GB 显存，而每步只有 32×50 token，GPU 大部分时间在等
# CPU 侧的组批/注入循环（实测单卡利用率约 57%）。同时跑多路可把墙钟时间压到 1/JOBS，
# 且**不改变任何 run 的结果**（同 batch、同种子、同代码路径，进程间无共享状态）。
#
# 用法（本机，沿用 /root/gmcm 约定）：
#   python code/cloud_ssh.py put code/t17_one_run.sh /root/gmcm/t17_one_run.sh
#   python code/cloud_ssh.py put code/cloud_run_t17.sh /root/gmcm/cloud_run_t17.sh
#   python code/cloud_ssh.py exec "bash /root/gmcm/cloud_run_t17.sh"                 # 默认 5 路并行
#   python code/cloud_ssh.py exec "JOBS=6 VARIANTS='selfmm dlfr' bash /root/gmcm/cloud_run_t17.sh"
#   python code/cloud_ssh.py exec "tail -20 /root/gmcm/logs/t17_batch.log"           # 看进度
#
# 产出：/root/gmcm/output_t17/<variant>_s<seed>/（metrics.json + history.csv + 预测 npz/csv）
#       收尾打包 /root/gmcm/t17_results.tar.gz；已完成 run 自动跳过（可反复重跑）。

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"
# shellcheck disable=SC1091
source ./env.sh
mkdir -p logs output_t17

SEEDS=${SEEDS:-"42 43 44 45 46 47"}
VARIANTS=${VARIANTS:-"base selfmm dlfr selfmm_dlfr"}
OUT_ROOT=${OUT_ROOT:-output_t17}
SCRIPT=${SCRIPT:-t17_variant_gpu.py}   # 训练脚本（t21 用 t21_small_data.py）
JOBS=${JOBS:-5}          # 并行路数：5 路约 15.5 GB 显存（单路 3.1 GB），24 GB 卡安全

# BERT 权重：包内不含，首次运行从魔搭下载（幂等）
if [ ! -f "$GMCM_BERT/config.json" ]; then
  echo "== 下载 BERT 权重（魔搭）=="
  python cloud_bert_setup.py 2>&1 | tail -5
fi

# 待跑清单（跳过已完成），每行 "<variant> <seed>"
TODO=()
for variant in $VARIANTS; do
  for seed in $SEEDS; do
    if [ -f "$OUT_ROOT/${variant}_s${seed}/metrics.json" ]; then
      echo "[skip] ${variant}_s${seed}"
    else
      TODO+=("$variant $seed")
    fi
  done
done

if [ ${#TODO[@]} -eq 0 ]; then
  echo "全部 run 已完成，无需训练"
else
  echo "== 待跑 ${#TODO[@]} 个 run，并行 ${JOBS} 路 =="
  printf '%s\n' "${TODO[@]}" | xargs -P "$JOBS" -n 2 \
    env ROOT="$ROOT" OUT_ROOT="$OUT_ROOT" SCRIPT="$SCRIPT" bash "$ROOT/t17_one_run.sh"
fi

tar czf t17_results.tar.gz -C "$OUT_ROOT" .
echo "完成 → $ROOT/t17_results.tar.gz"
echo "回传本机后：GMCM_T17_OUT=<解压目录> python code/q2/t17_aggregate.py"
