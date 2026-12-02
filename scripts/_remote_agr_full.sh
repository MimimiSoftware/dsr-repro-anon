#!/bin/bash
# Rebuild the CP-vs-DR agreement buckets for GDELT D-clean at FULL scale
# (q_stride 1, 504,718 directions) for 3 seeds x 2 backbones.
#
# Why: the published agreement table uses the 31,546-direction stride-16 dumps.
# The bucket assignment needs only the top-1 near-neighbour entity (val[:,0]),
# so k=8 is enough here; the scan itself (store keys) is the cost.
#   TeRDy     test scan ~1755 s
#   TCompoundE test scan ~ 660 s   => 3*(1755+660) ~ 2.0 h total
#
# The rank dumps are the full-scale ones already in results/local/dclean_full/.
set -u
cd /root/dsr || exit 1
mkdir -p results/local/agreement_full work

for BB in TeRDy TCompoundE; do
  if [ "$BB" = "TeRDy" ]; then STEM=TeRDy_GDELT; DUMPSTEM=TeRDy; else STEM=tcompounde_GDELT; DUMPSTEM=TCE; fi
  for S in 0 1 2; do
    TAG="GDELT_${BB}_s${S}"
    if [ "$S" = "0" ]; then SUF=""; else SUF="_s${S}"; fi
    DUMP="results/local/dclean_full/${DUMPSTEM}${SUF}_test_ranks.npz"
    echo "=== ${TAG} start $(date -Is) dump=${DUMP} ==="
    python3 code/knn/dense_knn_gpu.py \
      --data data/GDELT --runtime code/backbone \
      --run "runs/${STEM}_seed${S}" --split test --k 8 --q_stride 1 \
      --store-chunk 20000 --q-chunk 4096 \
      --stop_after_cache --cache "work/agrf_${TAG}_nb.npz" \
      --out "work/agrf_${TAG}_scan.json" || { echo "FAIL scan ${TAG} $(date -Is)"; continue; }
    python3 scripts/agreement_from_nb.py --ds GDELT --bb "$BB" --suffix "$SUF" \
      --dump "$DUMP" --combo "GDELT/${BB}" \
      --nb "work/agrf_${TAG}_nb.npz" --out "results/local/agreement_full/${TAG}.json" \
      || echo "FAIL buckets ${TAG} $(date -Is)"
    rm -f "work/agrf_${TAG}_nb.npz" "work/agrf_${TAG}_scan.base.npz" "work/agrf_${TAG}_scan.json"
    df -h / | tail -1
  done
done
echo "AGR_FULL_DONE $(date -Is)"
