#!/usr/bin/env bash
# Full public GDELT dual-source, seeds 1 and 2 (seed0 runs in _gfull.sh with the same grid).
# q_stride=1 => all 683,922 directions per split; same 9x9 coefficient grid as seed0.
set -u
cd /root/dsr
PY=python3
for S in 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  for SP in valid test; do
    NB=work/gfull_s${S}_${SP}_nb.npz
    echo "=== seed${S} ${SP} scan $(date -Is) ==="
    if [ ! -f "$NB" ]; then
      $PY code/knn/dense_knn_gpu.py \
        --data data/GDELT_public --runtime code/backbone --run $RUN \
        --split $SP --k 512 --q_stride 1 --stop_after_cache \
        --cache $NB --out work/gfull_s${S}_${SP}_scan.json 2>&1 | tail -3
    fi
    echo "=== seed${S} ${SP} eval $(date -Is) ==="
    if [ "$SP" = "valid" ]; then
      $PY code/knn/clean_eval.py \
        --data data/GDELT_public --runtime code/backbone --run $RUN \
        --backbone TeRDy --rank 6000 --split valid --nb $NB --q_stride 1 \
        --configs 256:0.05,512:0.1 \
        --cp_g1 0,0.5,1,2,5,12,20,40,80 --dr_g2 0,1,3,8,20,40,80,160,320 \
        --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum \
        --device cuda:0 --out results/local/gfull_s${S}_valid.json 2>&1 | tail -8
    else
      $PY code/knn/clean_eval.py \
        --data data/GDELT_public --runtime code/backbone --run $RUN \
        --backbone TeRDy --rank 6000 --split test --nb $NB --q_stride 1 \
        --picks results/local/gfull_s${S}_valid.json --cp_tau 30 --cp_beta 64 \
        --cp_mode std --cp_norm rowsum --device cuda:0 \
        --dump_ranks --out results/local/gfull_s${S}_test.json 2>&1 | tail -8
    fi
    rm -f $NB work/gfull_s${S}_${SP}_scan.base.npz
    echo "=== seed${S} ${SP} done $(date -Is) ==="
  done
done
echo "GFULL_S12_DONE $(date -Is)"
