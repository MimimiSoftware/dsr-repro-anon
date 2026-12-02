#!/bin/bash
# CP kernel width on the six main-table combinations: how much does the un-tuned
# tau_CP=30 default cost us?  Same protocol as the main table, only --cp_tau differs.
# Per combo: scan VALID -> pick (k,tau,g1,g2) on VALID-1 -> freeze on TEST -> CP-off pair.
set -u
cd /root/dsr || exit 1
export PYTHONUNBUFFERED=1
mkdir -p work/nb results/local/tau3

TAU=3
G1=0,0.5,1,2,5,12,20,40,80
G2=0,1,3,8,20,40,80,160,320

# <dataset> <run> <backbone> <rank> <k> <tau_dr> <stride>
COMBOS=""
COMBOS="${COMBOS} ICEWS14:TeRDy_ICEWS14_seed0:TeRDy:6000:512:0.05:1"
COMBOS="${COMBOS} ICEWS14:tcompounde_ICEWS14_seed0:TCompoundE:2000:256:0.05:1"
COMBOS="${COMBOS} ICEWS05-15:TeRDy_ICEWS05-15_seed0:TeRDy:8000:512:0.1:1"
COMBOS="${COMBOS} ICEWS05-15:tcompounde_ICEWS05-15_seed0:TCompoundE:2000:256:0.05:1"
COMBOS="${COMBOS} GDELT:TeRDy_GDELT_seed0:TeRDy:6000:256:0.1:16"
COMBOS="${COMBOS} GDELT:tcompounde_GDELT_seed0:TCompoundE:2000:128:0.1:16"

for C in ${COMBOS}; do
  DS=$(echo "${C}" | cut -d: -f1)
  RUN=$(echo "${C}" | cut -d: -f2)
  BB=$(echo "${C}" | cut -d: -f3)
  RK=$(echo "${C}" | cut -d: -f4)
  K=$(echo "${C}" | cut -d: -f5)
  TAUD=$(echo "${C}" | cut -d: -f6)
  ST=$(echo "${C}" | cut -d: -f7)
  TAG="${DS}_${BB}"
  echo "=== ${TAG} k=${K} tau_dr=${TAUD} tau_cp=${TAU} stride=${ST} $(date -Is) ==="

  for SP in valid test; do
    NB="work/nb/t3_${TAG}_${SP}.npz"
    python3 code/knn/dense_knn_gpu.py \
      --data "data/${DS}" --runtime code/backbone --run "runs/${RUN}" \
      --split "${SP}" --k "${K}" --q_stride "${ST}" --stop_after_cache \
      --cache "${NB}" --out "work/nb/t3_${TAG}_${SP}_scan.json" 2>&1 | tail -2
    if [ "${SP}" = "valid" ]; then
      python3 code/knn/clean_eval.py \
        --data "data/${DS}" --runtime code/backbone --run "runs/${RUN}" \
        --backbone "${BB}" --rank "${RK}" --split valid --filter auto \
        --nb "${NB}" --q_stride "${ST}" --configs "${K}:${TAUD}" \
        --cp_g1 ${G1} --dr_g2 ${G2} --cp_tau ${TAU} --cp_beta 64 \
        --cp_mode std --cp_norm rowsum --device cuda:0 \
        --label "${TAG}_tau3" --out "results/local/tau3/${TAG}_valid.json" 2>&1 | tail -6
    else
      python3 code/knn/clean_eval.py \
        --data "data/${DS}" --runtime code/backbone --run "runs/${RUN}" \
        --backbone "${BB}" --rank "${RK}" --split test --filter auto \
        --nb "${NB}" --q_stride "${ST}" \
        --picks "results/local/tau3/${TAG}_valid.json" --cp_tau ${TAU} --cp_beta 64 \
        --device cuda:0 --dump_ranks \
        --label "${TAG}_tau3" --out "results/local/tau3/${TAG}_test.json" 2>&1 | tail -6
    fi
    rm -f "${NB}"
  done
done
echo "TAU3_DONE $(date -Is)"
