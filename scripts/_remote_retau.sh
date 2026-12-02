#!/bin/bash
# P0 re-run with the CP kernel width that the ablation actually selected (tau=3),
# instead of the untuned default tau=30. Everything else identical to _p0.sh:
# g_CP/g_DR picked on VALID-1 only, TEST frozen, plus the CP-off control and shuffle.
set -u
cd /root/dsr || exit 1
PY=python3
ST=64
TAU=${TAU:-3}
G1="0,0.5,1,2,5,12,20,40,80"
G2="0,1,3,8,20,40,80,160,320"
mkdir -p results/local/retau

for S in 0 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  for SPLIT in valid test; do
    NB=work/retau_s${S}_${SPLIT}_nb.npz
    if [ ! -f "$NB" ]; then
      echo "=== scan $S $SPLIT $(date -Is) ==="
      $PY code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
        --run "$RUN" --split "$SPLIT" --k 512 --q_stride $ST \
        --stop_after_cache --cache "$NB" --out work/retau_s${S}_${SPLIT}_scan.json \
        2>&1 | tail -3
    fi
    OUT=results/local/retau/retau_s${S}_${SPLIT}.json
    if [ ! -f "$OUT" ]; then
      echo "=== eval $S $SPLIT tau=$TAU $(date -Is) ==="
      if [ "$SPLIT" = "valid" ]; then
        $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
          --run "$RUN" --backbone TeRDy --rank 6000 --split valid --filter auto \
          --nb "$NB" --q_stride $ST --configs 256:0.05,512:0.1 \
          --cp_g1 "$G1" --dr_g2 "$G2" --cp_tau $TAU --cp_beta 64 \
          --cp_mode std --cp_norm rowsum --device cuda:0 \
          --label "retau_s${S}_valid" --out "$OUT" 2>&1 | tail -6
      else
        $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
          --run "$RUN" --backbone TeRDy --rank 6000 --split test --filter auto \
          --nb "$NB" --q_stride $ST --picks results/local/retau/retau_s${S}_valid.json \
          --cp_tau $TAU --cp_beta 64 --cp_mode std --cp_norm rowsum \
          --device cuda:0 --dump_ranks \
          --label "retau_s${S}_test" --out "$OUT" 2>&1 | tail -6
      fi
    fi
  done
  # CP-off control at the joint (k,tau_DR,g_DR) with CP disabled
  PICK=$($PY -c "import json;d=json.load(open('results/local/retau/retau_s${S}_valid.json'));b=d['picks']['both'];print('%d %.6f %.6f'%(b['k'],b['tau'],b['g2']))")
  PK=$(echo $PICK | cut -d' ' -f1); PT=$(echo $PICK | cut -d' ' -f2); PG2=$(echo $PICK | cut -d' ' -f3)
  echo "=== cp-off seed $S joint k=$PK tau=$PT g2=$PG2 $(date -Is) ==="
  $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
    --run runs/teRDy_GDELT_public_seed${S} --backbone TeRDy --rank 6000 \
    --split test --filter auto --nb work/retau_s${S}_test_nb.npz --q_stride $ST \
    --configs "${PK}:${PT}" --arms dr --cp_g1 0 --dr_g2 "$PG2" \
    --cp_tau $TAU --cp_beta 64 --cp_mode std --cp_norm rowsum --device cuda:0 \
    --label "retau_s${S}_cpoff" --out results/local/retau/retau_s${S}_cpoff.json \
    2>&1 | tail -3
  rm -f work/retau_s${S}_valid_nb.npz
done

echo "RETAU_DONE $(date -Is)"
