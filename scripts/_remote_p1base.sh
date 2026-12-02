#!/bin/bash
# Same-script TEST evaluation of the rank-2000 TCompoundE backbones, so the
# rank-4000 comparison is one-variable under identical filter tables.
set -u
cd /root/dsr || exit 1
export PYTHONUNBUFFERED=1
for DS in ICEWS14 ICEWS05-15; do
  RUN="runs/tcompounde_${DS}_seed0"
  [ -d "${RUN}" ] || { echo "=== SKIP ${DS} (no ${RUN}) ==="; continue; }
  echo "=== EVAL ${DS} rank2000 $(date -Is) ==="
  python3 code/knn/eval_backbone_test.py \
    --data "data/${DS}" --runtime code/backbone --run "${RUN}" \
    --src code/knn --split test --out "results/local/tce_r2000_${DS}_test.json" 2>&1 | tail -10
done
echo "P1_BASE_EVAL_DONE $(date -Is)"
