#!/bin/bash
# Second pass on the CP kernel: locate the turning point (tau -> 1, 2) and probe
# a larger relation bonus. Same protocol as _cpvar.sh (g1 picked on VALID-1).
set -u
cd /root/dsr || exit 1
PY=python3
ST=64
VAR="cp_tau1_beta64:1:64,cp_tau2_beta64:2:64,cp_tau5_beta64:5:64,cp_tau3_beta256:3:256,cp_tau3_beta16:3:16"
G="0,0.02,0.1,0.5,2,5,12,20,40,80"
mkdir -p results/local/cpvar2

for S in 0 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  for SPLIT in valid test; do
    OUT=results/local/cpvar2/cpvar2_s${S}_${SPLIT}.json
    [ -f "$OUT" ] && { echo "[skip] $OUT"; continue; }
    echo "=== seed $S $SPLIT $(date -Is) ==="
    $PY code/knn/cp_only.py \
      --data data/GDELT_public --runtime code/backbone --run "$RUN" \
      --backbone TeRDy --rank 6000 --split "$SPLIT" --filter auto \
      --q_stride $ST --variants "$VAR" --g1 "$G" --chunk 4096 \
      --device cuda:0 --label "cpvar2_s${S}_${SPLIT}" --out "$OUT" \
      2>&1 | tail -10
  done
done

echo "CPVAR2_DONE $(date -Is)"
