#!/bin/bash
# Rebuild the CP-vs-DR agreement buckets for GDELT (3 seeds x 2 backbones).
#
# Local GPU hit "CUDA error: device-side assert triggered" on this combination, and
# the 3090 is idle; GDELT test caches are tiny (31,546 queries at q_stride 16), so
# one pass here is much cheaper than debugging the local driver.
set -u
cd /root/dsr || exit 1
mkdir -p results/local/agreement work

for BB in TeRDy TCompoundE; do
  if [ "$BB" = "TeRDy" ]; then STEM=TeRDy_GDELT; else STEM=tcompounde_GDELT; fi
  for S in 0 1 2; do
    TAG="GDELT_${BB}_s${S}"
    if [ "$S" = "0" ]; then SUF=""; else SUF="_s${S}"; fi
    echo "=== ${TAG} $(date -Is) ==="
    python3 code/knn/dense_knn_gpu.py \
      --data data/GDELT --runtime code/backbone \
      --run "runs/${STEM}_seed${S}" --split test --k 512 --q_stride 16 \
      --store-chunk 20000 --q-chunk 4096 \
      --stop_after_cache --cache "work/agr_${TAG}_nb.npz" \
      --out "work/agr_${TAG}_scan.json" || { echo "FAIL scan ${TAG}"; continue; }
    if [ -z "$SUF" ]; then
      python3 scripts/agreement_from_nb.py --ds GDELT --bb "$BB" \
        --nb "work/agr_${TAG}_nb.npz" --out "results/local/agreement/${TAG}.json" \
        || echo "FAIL buckets ${TAG}"
    else
      python3 scripts/agreement_from_nb.py --ds GDELT --bb "$BB" --suffix "$SUF" \
        --nb "work/agr_${TAG}_nb.npz" --out "results/local/agreement/${TAG}.json" \
        || echo "FAIL buckets ${TAG}"
    fi
    rm -f "work/agr_${TAG}_nb.npz" "work/agr_${TAG}_scan.base.npz" "work/agr_${TAG}_scan.json"
  done
done
echo "AGR_GDELT_DONE $(date -Is)"