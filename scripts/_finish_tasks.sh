#!/usr/bin/env bash
# Finish the remaining supplementary tasks in one sequential chain so the disk stays
# under control (a full run needs ~1.5 GB of neighbour caches at a time).
#   1) Task 4 form-only for ICEWS05-15 (tie/zero already written before the disk filled)
#   2) Task 2 freq for ICEWS05-15 (needs seed0/1/2)
#   3) Task 6b timing for ICEWS05-15 + GDELT
#   4) Task 5 tau3 for ICEWS05-15 + GDELT (caches deleted right after)
#   5) Task 7 agreement for all three datasets x 3 seeds (k=8 caches, deleted after each)
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper
VARS="cp_default:30:64,cp_flat:1e9:0,cp_flat_beta:1e9:64,cp_notime_bonus_off:30:0"
G1F="0,0.002,0.005,0.02,0.1,0.5,2,5,12,20,40,80"
CFG="128:0.05,256:0.05,512:0.05,128:0.1,256:0.1,512:0.1"
mkdir -p "$OUT/freq" "$OUT/timing" "$OUT/tau3" "$OUT/agreement" "$OUT/review" work

free() { df -h / | tail -1; }

echo "=== [1/5] task4 form ICEWS05-15 $(date -Iseconds) ==="
NB="work/rv_ICEWS05-15_test_nb.npz"
if [ ! -f "$NB" ]; then
  $PY code/knn/dense_knn_gpu.py --data data/ICEWS05-15 --runtime code/backbone \
    --run runs/tcompounde_paper_ICEWS05-15_seed0 --split test --k 512 --q_stride 1 \
    --store-chunk 20000 --q-chunk 4096 --stop_after_cache --cache "$NB" \
    --out work/rv_ICEWS05-15_scan.json || echo "[warn] cache rebuild failed"
fi
$PY scripts/form_compare_main.py --data data/ICEWS05-15 --runtime code/backbone \
  --run runs/tcompounde_paper_ICEWS05-15_seed0 --backbone TCompoundE --rank 8000 \
  --split test --nb "$NB" --k 512 --tau 0.05 --label ICEWS05-15_TCompoundE \
  --out "$OUT/review/form_ICEWS05-15_TCE.json" || echo "[warn] form 05-15 failed"
rm -f "$NB"; free

echo "=== [2/5] task2 freq ICEWS05-15 $(date -Iseconds) ==="
for S in 0 1 2; do
  RUN="runs/tcompounde_paper_ICEWS05-15_seed${S}"
  [ -f "$RUN/best.pt" ] || { echo "[skip] seed$S ckpt missing"; continue; }
  for SP in valid test; do
    $PY code/knn/cp_only.py --data data/ICEWS05-15 --runtime code/backbone --run "$RUN" \
      --backbone TCompoundE --rank 8000 --split "$SP" --filter auto --q_stride 1 \
      --variants "$VARS" --g1 "$G1F" --label freq_ICEWS05-15 \
      --out "$OUT/freq/ICEWS05-15_s${S}_${SP}.json" || echo "[warn] freq seed$S $SP"
  done
done

echo "=== [3/5] task6b timing 05-15 + GDELT $(date -Iseconds) ==="
bash _task6_one.sh "ICEWS05-15 GDELT" > work/task6b.log 2>&1 || echo "[warn] timing"
free

echo "=== [4/5] task5 tau3 05-15 + GDELT $(date -Iseconds) ==="
bash _task5_part.sh ICEWS05-15 > work/task5_0515.log 2>&1 || echo "[warn] tau3 05-15"
rm -f work/tau3_*_nb.npz
free
bash _task5_part.sh GDELT > work/task5_gdelt.log 2>&1 || echo "[warn] tau3 GDELT"
rm -f work/tau3_*_nb.npz
free

echo "=== [5/5] task7 agreement $(date -Iseconds) ==="
bash _task7_agreement.sh "ICEWS14 ICEWS05-15 GDELT_DCLEAN" "0 1 2" > work/task7.log 2>&1 || echo "[warn] agreement"
free
echo FINISH_TASKS_DONE $(date -Iseconds)
