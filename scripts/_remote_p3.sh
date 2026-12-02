#!/bin/bash
# P3: rebuild the bucketed tables (coverage / CP-DR agreement) with the FINAL configuration
# of each combination instead of the older diagnostic batch.
# One combo per line: <dataset> <run> <backbone> <rank> <k> <tau> <g_CP> <g_DR> <stride>
set -u
cd /root/dsr || exit 1
export PYTHONUNBUFFERED=1
mkdir -p results/local/buckets_final work/nb

COMBOS=""
COMBOS="${COMBOS} ICEWS14:TeRDy_ICEWS14_seed0:TeRDy:6000:512:0.05:0.005:0.3:1"
COMBOS="${COMBOS} ICEWS14:tcompounde_ICEWS14_seed0:TCompoundE:2000:256:0.05:0.02:1:1"
COMBOS="${COMBOS} GDELT:TeRDy_GDELT_seed0:TeRDy:6000:256:0.1:5:10:16"
COMBOS="${COMBOS} GDELT:tcompounde_GDELT_seed0:TCompoundE:2000:128:0.1:20:80:16"
COMBOS="${COMBOS} ICEWS05-15:TeRDy_ICEWS05-15_seed0:TeRDy:8000:512:0.1:0.02:0.3:1"
COMBOS="${COMBOS} ICEWS05-15:tcompounde_ICEWS05-15_seed0:TCompoundE:2000:256:0.05:0.1:3:1"

for C in ${COMBOS}; do
  DS=$(echo "${C}" | cut -d: -f1)
  RUN=$(echo "${C}" | cut -d: -f2)
  BB=$(echo "${C}" | cut -d: -f3)
  RK=$(echo "${C}" | cut -d: -f4)
  K=$(echo "${C}" | cut -d: -f5)
  TAU=$(echo "${C}" | cut -d: -f6)
  G1=$(echo "${C}" | cut -d: -f7)
  G2=$(echo "${C}" | cut -d: -f8)
  ST=$(echo "${C}" | cut -d: -f9)
  TAG="${DS}_${BB}"
  NB="work/nb/p3_${TAG}.npz"
  echo "=== ${TAG} k=${K} tau=${TAU} g1=${G1} g2=${G2} stride=${ST} $(date -Is) ==="

  python3 code/knn/dense_knn_gpu.py \
    --data "data/${DS}" --runtime code/backbone --run "runs/${RUN}" \
    --split test --k "${K}" --q_stride "${ST}" --stop_after_cache \
    --cache "${NB}" --out "work/nb/p3_${TAG}_scan.json" 2>&1 | tail -3

  python3 code/knn/bucket_ranks.py \
    --data "data/${DS}" --runtime code/backbone --run "runs/${RUN}" \
    --backbone "${BB}" --rank "${RK}" --nb "${NB}" --split test --filter auto \
    --q_stride "${ST}" --k "${K}" --tau "${TAU}" \
    --g1 "${G1}" --g2 "${G2}" --g1_cp "${G1}" --g2_dr "${G2}" \
    --cp_tau 30 --cp_beta 64 --tag "${TAG}" \
    --out results/local/buckets_final 2>&1 | tail -4

  rm -f "${NB}"
done

python3 code/knn/analyze_buckets.py \
  --dir results/local/buckets_final \
  --tags ICEWS14_TeRDy,ICEWS14_TCompoundE,GDELT_TeRDy,GDELT_TCompoundE,ICEWS05-15_TeRDy,ICEWS05-15_TCompoundE \
  --boot 5000 --out results/local/buckets_final_analysis.json 2>&1 | tail -10

echo "P3_DONE $(date -Is)"
