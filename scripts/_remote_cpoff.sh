#!/bin/bash
# TEST-side CP-off isolation for the joint config of each seed.
set -euo pipefail
cd /root/dsr
export DSR_ROOT=/root/dsr

for S in 1 2; do
  RUN=runs/teRDy_GDELT_public_seed${S}
  echo "=== seed${S} ==="
  python3 code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
    --run $RUN --split test --k 512 --q_stride 64 \
    --stop_after_cache --cache work/tmp_s${S}_test_nb.npz \
    --out work/tmp_s${S}_test_scan.json 2>&1 | tail -2

  # joint config for this seed (read from its VALID json), then g1=0 at the same (k,tau,g2)
  read -r K TAU G1 G2 <<<"$(python3 -c "
import json
p=json.load(open('results/local/gpub_s${S}_valid.json'))['picks']['both']
print(int(p['k']), p['tau'], p['g1'], p['g2'])")"
  echo "joint: k=$K tau=$TAU g1=$G1 g2=$G2"

  python3 code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
    --run $RUN --backbone TeRDy --rank 6000 --split test \
    --nb work/tmp_s${S}_test_nb.npz --q_stride 64 \
    --configs ${K}:${TAU} --cp_g1 0 --dr_g2 ${G2} --arms dr \
    --device cuda:0 --label CPOFF_s${S} \
    --out results/local/gpub_s${S}_cpoff_test.json 2>&1 | tail -3
done
echo "CPOFF_DONE"
