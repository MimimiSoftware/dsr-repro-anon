#!/bin/bash
# P0 seed0: full dual-source on the PUBLIC GDELT split, coefficients chosen on VALID only.
set -euo pipefail
cd /root/dsr
export DSR_ROOT=/root/dsr
export https_proxy= http_proxy=

S=${S:-0}
ST=${ST:-64}
RUN=runs/teRDy_GDELT_public_seed${S}
LOG=work/p0_s${S}.log
mkdir -p work results/local

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

echo "[$(ts)] === P0 seed${S} start (stride ${ST}) ===" | tee -a $LOG

# 1) VALID neighbour cache (+ backbone scores)
echo "[$(ts)] step1: VALID scan" | tee -a $LOG
python3 code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
  --run $RUN --split valid --k 512 --q_stride $ST \
  --stop_after_cache --cache work/gpub_s${S}_valid_nb.npz \
  --out work/gpub_s${S}_valid_scan.json 2>&1 | tee -a $LOG

# 2) VALID grid: joint 9x9 plus both single-source arms and pure retrieval, all including 0
echo "[$(ts)] step2: VALID select" | tee -a $LOG
python3 code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
  --run $RUN --backbone TeRDy --rank 6000 --split valid \
  --nb work/gpub_s${S}_valid_nb.npz --q_stride $ST \
  --configs 256:0.05,512:0.1 \
  --cp_g1 0,0.5,1,2,5,12,20,40,80 --dr_g2 0,1,3,8,20,40,80,160,320 \
  --device cuda:0 \
  --out results/local/gpub_s${S}_valid.json 2>&1 | tee -a $LOG

# 3) TEST neighbour cache, then the frozen pick
echo "[$(ts)] step3: TEST scan" | tee -a $LOG
python3 code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
  --run $RUN --split test --k 512 --q_stride $ST \
  --stop_after_cache --cache work/gpub_s${S}_test_nb.npz \
  --out work/gpub_s${S}_test_scan.json 2>&1 | tee -a $LOG

echo "[$(ts)] step4: TEST frozen pick" | tee -a $LOG
python3 code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
  --run $RUN --backbone TeRDy --rank 6000 --split test \
  --nb work/gpub_s${S}_test_nb.npz --q_stride $ST \
  --picks results/local/gpub_s${S}_valid.json \
  --device cuda:0 --dump_ranks \
  --out results/local/gpub_s${S}_test.json 2>&1 | tee -a $LOG

# 4) shuffled-value control on the same TEST cache
echo "[$(ts)] step5: TEST shuffled values" | tee -a $LOG
python3 code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
  --run $RUN --backbone TeRDy --rank 6000 --split test \
  --nb work/gpub_s${S}_test_nb.npz --q_stride $ST --shuffle_values \
  --picks results/local/gpub_s${S}_valid.json \
  --device cuda:0 \
  --out results/local/gpub_s${S}_test_shuffled.json 2>&1 | tee -a $LOG

echo "[$(ts)] === P0 seed${S} DONE ===" | tee -a $LOG
