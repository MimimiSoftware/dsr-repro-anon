#!/bin/bash
# TEST evaluation of the rank-4000 TCompoundE backbones (reviewer item 04).
set -u
cd /root/dsr || exit 1
export PYTHONUNBUFFERED=1
for DS in ICEWS14 ICEWS05-15; do
  RUN="runs/tcompounde_${DS}_r4000_seed0"
  echo "=== EVAL ${DS} rank4000 $(date -Is) ==="
  python3 code/knn/eval_backbone_test.py \
    --data "data/${DS}" --runtime code/backbone --run "${RUN}" \
    --src code/knn --split test --out "results/local/tce_r4000_${DS}_test.json" 2>&1 | tail -12
done
echo "P1_EVAL_DONE $(date -Is)"
