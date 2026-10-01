#!/usr/bin/env bash
# 云端启动 Q2 多模态联合微调（t8）
#
# 用法（本机）：
#   python code/cloud_ssh.py exec "bash /root/gmcm/cloud_run_t8.sh smoke"    # 小规模验证（约 1~2 分钟）
#   python code/cloud_ssh.py exec "bash /root/gmcm/cloud_run_t8.sh full"     # 全量（后台，1~2 小时）
# 查看进度：
#   python code/cloud_ssh.py exec "tail -30 /root/gmcm/logs/t8_full.log"

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"
# shellcheck disable=SC1091
source ./env.sh
mkdir -p logs output/q2

MODE="${1:-full}"

if [ "$MODE" = "smoke" ]; then
  export GMCM_MM_FT_TRAIN_N=256
  export GMCM_MM_FT_EPOCHS=1
  export GMCM_MM_FT_ABLATION=0
  echo "[smoke] 小规模验证：256 条 / 1 轮 / 跳过 32 组消融"
  python -u code/q2/t8_finetune_mm.py 2>&1 | tee logs/t8_smoke.log | grep -E "INFO|Error|Traceback" | tail -25
  echo "[smoke] 结束"
  exit 0
fi

if [ "$MODE" != "full" ]; then
  echo "未知模式：$MODE（可选 smoke / full）" >&2
  exit 2
fi

LOG=logs/t8_full.log
if [ -f "$LOG" ] && pgrep -f t8_finetune_mm.py > /dev/null; then
  echo "[full] 已有 t8 进程在运行，未重复启动"
  exit 0
fi

echo "[full] 全量训练启动（含 32 组消融 + 附件3 推理）"
setsid nohup python -u code/q2/t8_finetune_mm.py > "$LOG" 2>&1 < /dev/null &
echo "PID=$!"
echo "日志：$LOG"
echo "查看进度：tail -f $LOG"
