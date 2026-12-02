#!/bin/bash
# Finish the CP kernel-width sweep on the dual-source model: tau=1 and tau=2,
# same protocol as _retau.sh (g picked on VALID-1, TEST frozen, CP-off control).
set -u
cd /root/dsr || exit 1
PY=python3
ST=64
G1="0,0.5,1,2,5,12,20,40,80"
G2="0,1,3,8,20,40,80,160,320"

for TAU in 1 2; do
  DIR=results/local/retau_t${TAU}
  mkdir -p "$DIR"
  for S in 0 1 2; do
    RUN=runs/teRDy_GDELT_public_seed${S}
    for SPLIT in valid test; do
      NB=work/rt${TAU}_s${S}_${SPLIT}_nb.npz
      SRC=work/retau_s${S}_${SPLIT}_nb.npz
      # the neighbour cache does not depend on tau_CP; reuse if still present
      if [ ! -f "$NB" ]; then
        if [ -f "$SRC" ]; then ln -sf "$(basename $SRC)" "$NB"; else
          $PY code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
            --run "$RUN" --split "$SPLIT" --k 512 --q_stride $ST --stop_after_cache \
            --cache "$NB" --out work/rt${TAU}_s${S}_${SPLIT}_scan.json 2>&1 | tail -2
        fi
      fi
      OUT=$DIR/retau_t${TAU}_s${S}_${SPLIT}.json
      [ -f "$OUT" ] && { echo "[skip] $OUT"; continue; }
      echo "=== tau=$TAU seed $S $SPLIT $(date -Is) ==="
      if [ "$SPLIT" = "valid" ]; then
        $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
          --run "$RUN" --backbone TeRDy --rank 6000 --split valid --filter auto \
          --nb "$NB" --q_stride $ST --configs 256:0.05,512:0.1 \
          --cp_g1 "$G1" --dr_g2 "$G2" --cp_tau $TAU --cp_beta 64 \
          --cp_mode std --cp_norm rowsum --device cuda:0 \
          --label "retau_t${TAU}_s${S}_valid" --out "$OUT" 2>&1 | grep -E '\[pick\] both|\[base\]'
      else
        $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
          --run "$RUN" --backbone TeRDy --rank 6000 --split test --filter auto \
          --nb "$NB" --q_stride $ST --picks "$DIR/retau_t${TAU}_s${S}_valid.json" \
          --cp_tau $TAU --cp_beta 64 --cp_mode std --cp_norm rowsum \
          --device cuda:0 --dump_ranks \
          --label "retau_t${TAU}_s${S}_test" --out "$OUT" 2>&1 | grep -E '\[pick\] both|\[base\]'
      fi
    done
    PICK=$($PY -c "import json;d=json.load(open('$DIR/retau_t${TAU}_s${S}_valid.json'));b=d['picks']['both'];print('%d %.6f %.6f'%(b['k'],b['tau'],b['g2']))")
    PK=$(echo $PICK | cut -d' ' -f1); PT=$(echo $PICK | cut -d' ' -f2); PG2=$(echo $PICK | cut -d' ' -f3)
    echo "=== tau=$TAU cp-off seed $S k=$PK tau=$PT g2=$PG2 $(date -Is) ==="
    $PY code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
      --run runs/teRDy_GDELT_public_seed${S} --backbone TeRDy --rank 6000 \
      --split test --filter auto --nb work/rt${TAU}_s${S}_test_nb.npz --q_stride $ST \
      --configs "${PK}:${PT}" --arms dr --cp_g1 0 --dr_g2 "$PG2" \
      --cp_tau $TAU --cp_beta 64 --cp_mode std --cp_norm rowsum --device cuda:0 \
      --label "retau_t${TAU}_s${S}_cpoff" --out "$DIR/retau_t${TAU}_s${S}_cpoff.json" \
      2>&1 | grep -E '\[pick\] dr'
    rm -f "work/rt${TAU}_s${S}_valid_nb.npz"
  done
done

# cleanup the caches this chain created (they are regenerated in ~1 min)
rm -f work/rt*_s*_test_nb.npz work/rt*_s*_test_scan.base.npz work/rt*_s*_valid_scan.base.npz
echo "RETAU_T12_DONE $(date -Is)"
