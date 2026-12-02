#!/bin/bash
# Rebuild the coverage / agreement bucket tables for seeds 1 and 2 with each
# seed's own VALID-1-selected joint configuration.
#
# Usage on the server:  bash /root/dsr/_buckets_seeds.sh 2>&1 | tee -a work/buckets_seeds.log
set -u
cd /root/dsr || exit 1
OUT=results/local/buckets_seeds
mkdir -p "$OUT" work/nb

TABLE=/root/dsr/bucket_seed_table.txt
echo "=== BUCKETS_SEEDS start $(date -Is) ==="

run_one() {
  local ds=$1 bb=$2 tag=$3 model=$4 rank=$5 K=$6 TAU=$7 G1=$8 G2=$9 STRIDE=${10}
  local data run nb t0t  # placeholder
  case "$ds" in
    ICEWS14) data=data/ICEWS14 ;;
    ICEWS05-15) data=data/ICEWS05-15 ;;
    GDELT) data=data/GDELT ;;
  esac
  case "$bb" in
    TeRDy)
      case "$ds" in
        ICEWS14) run=runs/TeRDy_ICEWS14_seed${tag#s} ;;
        ICEWS05-15) run=runs/TeRDy_ICEWS05-15_seed${tag#s} ;;
        GDELT) run=runs/TeRDy_GDELT_seed${tag#s} ;;
      esac ;;
    TCompoundE)
      case "$ds" in
        ICEWS14) run=runs/tcompounde_ICEWS14_seed${tag#s} ;;
        ICEWS05-15) run=runs/tcompounde_ICEWS05-15_seed${tag#s} ;;
        GDELT) run=runs/tcompounde_GDELT_seed${tag#s} ;;
      esac ;;
  esac
  nb="work/nb/bk_${ds}_${bb}_${tag}.npz"
  echo "--- ${ds}/${bb} ${tag} ${K}:${TAU} g=(${G1},${G2}) stride=${STRIDE} $(date -Is) ---"
  python3 code/knn/dense_knn_gpu.py \
      --data "$data" --runtime code/backbone --run "$run" --split test \
      --k "$K" --q_stride "$STRIDE" --stop_after_cache --cache "$nb" \
      --out "work/bk_${ds}_${bb}_${tag}_scan.json" || { echo "[fail] scan $ds $bb $tag"; return 1; }
  python3 code/knn/bucket_ranks.py \
      --data "$data" --runtime code/backbone --run "$run" --backbone "$model" --rank "$rank" \
      --nb "$nb" --split test --q_stride "$STRIDE" --k "$K" --tau "$TAU" \
      --g1 "$G1" --g2 "$G2" --g1_cp "$G1" --g2_dr "$G2" \
      --cp_tau 30 --cp_beta 64 --tag "${ds}_${bb}_${tag}" --out "$OUT" || { echo "[fail] bucket $ds $bb $tag"; return 1; }
  rm -f "$nb" "work/bk_${ds}_${bb}_${tag}_scan.base.npz"
  df -h / | tail -1
}

while IFS='|' read -r ds bb tag model rank K TAU G1 G2 STRIDE; do
  [ -z "${ds:-}" ] && continue
  if [ -f "$OUT/${ds}_${bb}_${tag}_ranks.npz" ]; then
    echo "[skip] ${ds}_${bb}_${tag} exists"
    continue
  fi
  run_one "$ds" "$bb" "$tag" "$model" "$rank" "$K" "$TAU" "$G1" "$G2" "$STRIDE"
done < "$TABLE"

python3 code/knn/analyze_buckets.py --dir "$OUT" \
    --tags "$(ls "$OUT" | grep -o '.*_ranks.npz' | sed 's/_ranks.npz//' | paste -sd, -)" \
    --boot 5000 --out "${OUT}_analysis.json" || echo "[fail] analyze"

echo "BUCKETS_SEEDS_DONE $(date -Is)"