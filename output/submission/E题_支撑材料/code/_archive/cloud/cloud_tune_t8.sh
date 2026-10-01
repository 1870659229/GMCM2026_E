#!/usr/bin/env bash
# 云端 t8 超参搜索
#
# 动机：默认配置（epochs=5 / patience=2）在第 2 轮就选最优、第 4 轮早停，
# BERT 文本塔几乎没微调开 —— 分类指标因此落后于冻特征主干。
# GPU 上单次全量只要约 56 秒，适合做小规模超参扫描。
#
# 用法：python code/cloud_ssh.py exec "bash /root/gmcm/cloud_tune_t8.sh"

set -euo pipefail

ROOT=/root/gmcm
cd "$ROOT"
# shellcheck disable=SC1091
source ./env.sh

TUNE_DIR="$ROOT/output/tune"
mkdir -p "$TUNE_DIR"

# 逐行：名称  epochs  patience  lr_head  lr_bert
CONFIGS="
A_long10     10  3  0.0003  0.00002
B_head1e4    10  3  0.0001  0.00002
C_pat4       12  4  0.0003  0.00002
"

run_one() {
  local name="$1" epochs="$2" pat="$3" lr_head="$4" lr_bert="$5"
  local out="$TUNE_DIR/$name"
  mkdir -p "$out"
  echo "==== $name : epochs=$epochs patience=$pat lr_head=$lr_head lr_bert=$lr_bert ===="
  export GMCM_OUT="$out"
  export GMCM_MM_FT_EPOCHS="$epochs"
  export GMCM_MM_FT_PATIENCE="$pat"
  export GMCM_MM_FT_LR_HEAD="$lr_head"
  export GMCM_FT_LR="$lr_bert"
  python -u code/q2/t8_finetune_mm.py > "$out/run.log" 2>&1 || {
    echo "  失败，末尾日志："
    tail -5 "$out/run.log"
    return 0
  }
  grep -E "^.*epoch [0-9]+/" "$out/run.log" | sed 's/^/  /' || true
  python - "$out" <<'PY'
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1], "t8_finetune_mm_metrics.json").read_text())
b = d["train"]["best"]
print("  -> best epoch=%d acc=%.4f f1m=%.4f f1w=%.4f mae=%.4f corr=%.4f"
      % (b["epoch"], b["acc"], b["f1_macro"], b["f1_weighted"], b["mae"], b["pearson"]))
PY
}

echo "$CONFIGS" | while read -r name epochs pat lr_head lr_bert; do
  [ -z "${name:-}" ] && continue
  run_one "$name" "$epochs" "$pat" "$lr_head" "$lr_bert"
done

echo
echo "==== 汇总 ===="
for f in "$TUNE_DIR"/*/t8_finetune_mm_metrics.json; do
  [ -f "$f" ] || continue
  python - "$f" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
d = json.loads(p.read_text())
b = d["train"]["best"]
print("%-12s acc=%.4f f1m=%.4f f1w=%.4f mae=%.4f corr=%.4f (epoch %d, %s)"
      % (p.parent.name, b["acc"], b["f1_macro"], b["f1_weighted"], b["mae"],
         b["pearson"], b["epoch"], d["total_seconds"]))
PY
done
echo "==== 搜索结束 ===="
