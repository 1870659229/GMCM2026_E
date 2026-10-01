#!/usr/bin/env bash
# 云端 M3S 多种子：先为精简数据补回 text 字段，再对多个种子各训一次
#
# 目的：M3S 目前只有单种子（Acc 0.6525），无法判断 +0.41 pp 是真实增益还是噪声。
# t8 的经验表明 728 条验证集上单种子差异可能纯属波动（种子间跨度可达 2.9 pp），
# 故 M3S 也必须给多种子统计才能写进论文。
#
# 用法：python code/cloud_ssh.py exec "bash /root/gmcm/cloud_run_m3s_seeds.sh"

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"
# shellcheck disable=SC1091
source ./env.sh

echo "==== [1] 为精简数据补回 text 字段 ===="
python -u cloud_add_text_field.py | tail -10

SPLIT_DATA="$ROOT/data/a2_with_text.pkl"
if [ ! -f "$SPLIT_DATA" ]; then
  echo "补字段失败，终止" >&2
  exit 1
fi

echo
echo "==== [2] M3S 多种子训练 ===="
export GMCM_A2="$SPLIT_DATA"
export GMCM_FULL_EPOCHS=20          # 单种子本机实测第 18 轮早停（最优第 10 轮）
for s in 42 43 44 45 46; do
  out="$ROOT/output/m3s_seeds/$s"
  mkdir -p "$out"
  echo "-- seed $s --"
  GMCM_SEED="$s" GMCM_OUT="$out" python -u code/q2/t13_meta_sampling.py \
    > "$out/run.log" 2>&1 || true
  tail -2 "$out/run.log" | sed 's/^/   /'
done

echo
echo "==== 汇总 ===="
python - "$ROOT" <<'PY'
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for s in ("42", "43", "44", "45", "46"):
    p = root / f"output/m3s_seeds/{s}/t13_m3s_metrics.json"
    if not p.is_file():
        continue
    b = json.loads(p.read_text())["train"]["best"]
    rows.append(b)
    print("seed %-3s acc=%.4f f1m=%.4f f1w=%.4f mae=%.4f corr=%.4f (ep %d)"
          % (s, b["acc"], b["f1_macro"], b["f1_weighted"], b["mae"], b["pearson"], b["epoch"]))

if rows:
    print("-" * 70)
    for key in ("acc", "f1_macro", "mae", "pearson"):
        v = [r[key] for r in rows]
        print("%-10s mean=%.4f sd=%.4f" % (key, st.mean(v), st.pstdev(v)))
    print("n = %d" % len(rows))
    print("主干对照: acc=0.6484 f1m=0.6254 mae=0.5960 corr=0.6465")
PY
echo "==== 结束 ===="
