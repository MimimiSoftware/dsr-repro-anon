#!/bin/bash
# CP variant / kernel ablation on the public GDELT split, 3 seeds, VALID + TEST.
# Purpose: quantify how much of the CP channel comes from the time kernel and the
# relation bonus versus a plain repeat count (P0 audit item C1).
set -u
cd /root/dsr || exit 1
PY=python3
ST=64
VAR="cp_tau30_beta64:30:64,cp_flat:1e9:0,cp_flat_beta:1e9:64,cp_tau30_beta0:30:0,cp_tau3_beta64:3:64,cp_tau10_beta64:10:64,cp_tau90_beta64:90:64,cp_tau30_beta8:30:8"
G="0,0.02,0.1,0.5,2,5,12,20,40,80"
mkdir -p results/local/cpvar

for S in 0 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  for SPLIT in valid test; do
    OUT=results/local/cpvar/cpvar_s${S}_${SPLIT}.json
    [ -f "$OUT" ] && { echo "[skip] $OUT"; continue; }
    echo "=== seed $S $SPLIT $(date -Is) ==="
    $PY code/knn/cp_only.py \
      --data data/GDELT_public --runtime code/backbone --run "$RUN" \
      --backbone TeRDy --rank 6000 --split "$SPLIT" --filter auto \
      --q_stride $ST --variants "$VAR" --g1 "$G" --chunk 4096 \
      --device cuda:0 --label "cpvar_s${S}_${SPLIT}" --out "$OUT" \
      2>&1 | tail -14
  done
done

echo "CPVAR_DONE $(date -Is)"
