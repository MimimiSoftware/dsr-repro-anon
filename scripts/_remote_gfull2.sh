#!/usr/bin/env bash
# Full-data public GDELT dual-source, 3 seeds.
# Selection: two-stage grid on the FULL VALID cache (coarse 5x5x2, then 3x3x2 refinement),
# which is equivalent to the 9x9x2 grid on a smooth surface but ~4x cheaper.
# Reporting: FULL TEST (683,922 directions), single frozen pick.
set -u
cd /root/dsr
PY=python3

coarse_g1="0,5,12,20,40"
coarse_g2="0,3,8,20,80"

for S in 0 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  VB=work/gfull_s${S}_valid_nb.npz
  TB=work/gfull_s${S}_test_nb.npz

  if [ ! -f "$VB" ]; then
    echo "=== seed${S} valid scan $(date -Is) ==="
    $PY code/knn/dense_knn_gpu.py \
      --data data/GDELT_public --runtime code/backbone --run $RUN \
      --split valid --k 512 --q_stride 1 --stop_after_cache \
      --cache $VB --out work/gfull_s${S}_valid_scan.json 2>&1 | tail -3
  else
    echo "=== seed${S} valid scan cached ==="
  fi

  echo "=== seed${S} valid coarse $(date -Is) ==="
  $PY code/knn/clean_eval.py \
    --data data/GDELT_public --runtime code/backbone --run $RUN \
    --backbone TeRDy --rank 6000 --split valid --nb $VB --q_stride 1 \
    --configs 256:0.05,512:0.1 \
    --cp_g1 $coarse_g1 --dr_g2 $coarse_g2 \
    --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
    --device cuda:0 --out results/local/gfull_s${S}_valid_coarse.json 2>&1 | tail -8

  # read the coarse pick and build a 3x3 refinement grid around it
  read R1 R2 <<< $($PY code/knn/refine_grid.py results/local/gfull_s${S}_valid_coarse.json)

  echo "=== seed${S} valid refine $R1 | $R2 $(date -Is) ==="

  $PY code/knn/clean_eval.py \
    --data data/GDELT_public --runtime code/backbone --run $RUN \
    --backbone TeRDy --rank 6000 --split valid --nb $VB --q_stride 1 \
    --configs 256:0.05,512:0.1 \
    --cp_g1 "$R1" --dr_g2 "$R2" \
    --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
    --device cuda:0 --out results/local/gfull_s${S}_valid.json 2>&1 | tail -8

  echo "=== seed${S} test scan $(date -Is) ==="
  $PY code/knn/dense_knn_gpu.py \
    --data data/GDELT_public --runtime code/backbone --run $RUN \
    --split test --k 512 --q_stride 1 --stop_after_cache \
    --cache $TB --out work/gfull_s${S}_test_scan.json 2>&1 | tail -3

  echo "=== seed${S} test eval $(date -Is) ==="
  $PY code/knn/clean_eval.py \
    --data data/GDELT_public --runtime code/backbone --run $RUN \
    --backbone TeRDy --rank 6000 --split test --nb $TB --q_stride 1 \
    --picks results/local/gfull_s${S}_valid.json --cp_tau 30 --cp_beta 64 \
    --cp_mode std --cp_norm rowsum --device cuda:0 \
    --dump_ranks --out results/local/gfull_s${S}_test.json 2>&1 | tail -8

  rm -f $VB $TB
  echo "=== seed${S} done $(date -Is) ==="
done
echo "GFULL_DONE $(date -Is)"
