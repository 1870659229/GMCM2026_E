#!/usr/bin/env bash
# T17/T21 单个 run 执行器（供并行调度调用，也可本机/云端单独使用）。
#
# 用法：bash code/t17_one_run.sh <variant> <seed>
# 环境：ROOT（默认 /root/gmcm）、OUT_ROOT（默认 output_t17）、
#       SCRIPT（默认 t17_variant_gpu.py；跑 t21 时设 SCRIPT=t21_small_data.py）
# 行为：已完成（metrics.json 存在）则跳过；失败只记录不中断调度池。
set -uo pipefail

VARIANT=${1:?用法: t17_one_run.sh <variant> <seed>}
SEED=${2:?用法: t17_one_run.sh <variant> <seed>}
ROOT=${ROOT:-/root/gmcm}
OUT_ROOT=${OUT_ROOT:-output_t17}
SCRIPT=${SCRIPT:-t17_variant_gpu.py}

cd "$ROOT"
if [ -f ./env.sh ]; then
  # shellcheck disable=SC1091
  source ./env.sh
fi

d="$ROOT/$OUT_ROOT/${VARIANT}_s${SEED}"
if [ -f "$d/metrics.json" ]; then
  echo "[skip] ${VARIANT}_s${SEED} 已完成"
  exit 0
fi

mkdir -p "$d" "$ROOT/logs"
# 变体名同时传入三套环境变量（t17→GMCM_VARIANT，t21→GMCM_T21_VARIANT，t22→GMCM_T22_MODE），
# 各自忽略与己无关的那个，避免为不同脚本写分支。
TAG="${SCRIPT%.py}"
LOG="$ROOT/logs/${TAG}_${VARIANT}_s${SEED}.log"
GMCM_VARIANT="$VARIANT" GMCM_T21_VARIANT="$VARIANT" GMCM_T22_MODE="$VARIANT" \
GMCM_SEED="$SEED" GMCM_T17_OUT="$d" \
GMCM_MM_FT_ABLATION=0 GMCM_T17_SAVE_PRED=1 \
  python "code/q2/$SCRIPT" > "$LOG" 2>&1
rc=$?

if [ "$rc" -ne 0 ]; then
  echo "[FAIL] ${VARIANT}_s${SEED} rc=$rc（见 $LOG）"
  tail -3 "$LOG"
fi
exit "$rc"
