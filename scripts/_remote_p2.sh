#!/bin/bash
# P2: the four missing timing cells (ICEWS05-15 x2, GDELT D-clean x2).
# Numerical self-check: each cell prints mrr, which must match the stored
# five-arm table (ICEWS05-15/TeRDy 0.7038, /TCE 0.6944, GDELT/TeRDy 0.4073,
# /TCE 0.4043).  If it does not, the run is wrong regardless of the timing.
set -u
cd /root/dsr || exit 1
PY=python3
OUT=results/local/timing
mkdir -p "$OUT"

run_one () {
  local tag="$1" ds="$2" run="$3" k="$4" tau="$5" g1="$6" g2="$7" st="$8"
  echo "=== $tag $(date -Is) ==="
  $PY code/knn/timing_stream.py \
    --data "data/$ds" --runtime code/backbone --run "runs/$run" \
    --split test --k "$k" --tau "$tau" --g1 "$g1" --g2 "$g2" \
    --q_stride "$st" --device cuda:0 --label "$tag" \
    --out "$OUT/$tag.json"
  echo "[exit] $tag rc=$? $(date -Is)"
}

run_one ICEWS05-15_TeRDy       ICEWS05-15 TeRDy_ICEWS05-15_seed0      512 0.1  0.02 0.3  1
run_one ICEWS05-15_TCompoundE  ICEWS05-15 tcompounde_ICEWS05-15_seed0 256 0.05 0.1  3.0  1
run_one GDELT_TeRDy            GDELT      TeRDy_GDELT_seed0           256 0.1  5.0  10.0 16
run_one GDELT_TCompoundE       GDELT      tcompounde_GDELT_seed0      128 0.1  20.0 80.0 16

echo "P2_DONE $(date -Is)"
ls -la "$OUT"
