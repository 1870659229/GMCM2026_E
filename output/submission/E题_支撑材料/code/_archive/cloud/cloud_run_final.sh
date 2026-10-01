#!/usr/bin/env bash
# t8 最终运行：默认配置（B 档：10 轮上限 / patience=3 / lr_head=1e-4）全量 + 多种子稳定性
#
# 用法：python code/cloud_ssh.py exec "bash /root/gmcm/cloud_run_final.sh"
#
# 用途：把超参搜索结果固化后的配置跑出**正式产物**（含 32 组消融 + 附件3 推理），
# 并用 seed 43/44 做多种子重复，给出指标的稳定性区间（单种子下 ±1 pp 的差异
# 可能只是噪声，728 条验证集上 1 个样本即 0.137 pp）。

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"
# shellcheck disable=SC1091
source ./env.sh
mkdir -p logs

echo "==== [1] 最终全量（默认配置）===="
unset GMCM_MM_FT_EPOCHS GMCM_MM_FT_PATIENCE GMCM_MM_FT_LR_HEAD GMCM_FT_LR \
      GMCM_MM_FT_ABLATION GMCM_OUT GMCM_MM_FT_TRAIN_N GMCM_SEED 2>/dev/null || true
python -u code/q2/t8_finetune_mm.py 2>&1 | tee logs/t8_final.log \
  | grep -E "epoch |最优权重|附件3|全部完成|消融矩阵|参数量" | tail -22

echo
echo "==== [2] 多种子稳定性（seed 43 / 44；seed 42 即上一步）===="
for s in 43 44; do
  out="$ROOT/output/seeds/$s"
  mkdir -p "$out"
  echo "-- seed $s --"
  GMCM_SEED="$s" GMCM_OUT="$out" GMCM_MM_FT_ABLATION=0 \
    python -u code/q2/t8_finetune_mm.py > "$out/run.log" 2>&1 || true
  grep -E "最优权重" "$out/run.log" | tail -1 || echo "  （失败）"
done

echo
echo "==== 种子汇总 ===="
python - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
main = root / "output/q2/t8_finetune_mm_metrics.json"
if main.is_file():
    rows.append(("42", json.loads(main.read_text())))
for s in ("43", "44"):
    p = root / f"output/seeds/{s}/t8_finetune_mm_metrics.json"
    if p.is_file():
        rows.append((s, json.loads(p.read_text())))

accs, f1ms, maes, corrs = [], [], [], []
for name, d in rows:
    b = d["train"]["best"]
    accs.append(b["acc"]); f1ms.append(b["f1_macro"])
    maes.append(b["mae"]); corrs.append(b["pearson"])
    print("seed %-3s acc=%.4f f1m=%.4f f1w=%.4f mae=%.4f corr=%.4f (epoch %d)"
          % (name, b["acc"], b["f1_macro"], b["f1_weighted"], b["mae"], b["pearson"], b["epoch"]))

if rows:
    import statistics as st
    print("-" * 66)
    print("n=%d 均值±标准差: acc=%.4f±%.4f f1m=%.4f±%.4f mae=%.4f±%.4f corr=%.4f±%.4f"
          % (len(rows), st.mean(accs), st.pstdev(accs), st.mean(f1ms), st.pstdev(f1ms),
             st.mean(maes), st.pstdev(maes), st.mean(corrs), st.pstdev(corrs)))
PY
echo "==== 结束 ===="
