#!/usr/bin/env bash
# Task 5 for one variant: joint DSR at tau_CP = 30 vs 3 with everything else frozen.
# Both runs use the SAME neighbour cache so the two columns are strictly comparable.
set -u
cd /root/dsr || exit 3
V="${1:?usage: _task5_part.sh <ICEWS14|ICEWS05-15|GDELT>}"
PY=python3
OUT=results/local/tce_paper/tau3
mkdir -p "$OUT" work
case "$V" in
  ICEWS14)    D=data/ICEWS14;    RUN=runs/tcompounde_paper_ICEWS14_seed0;    RANK=6000; K=256; TAU=0.05; G1=0.02; G2=0.3; QS=1  ;;
  ICEWS05-15) D=data/ICEWS05-15; RUN=runs/tcompounde_paper_ICEWS05-15_seed0; RANK=8000; K=512; TAU=0.05; G1=0.02; G2=0.3; QS=1  ;;
  GDELT)      D=data/GDELT;      RUN=runs/tcompounde_paper_GDELTdclean_seed0; RANK=6000; K=512; TAU=0.05; G1=5.0;  G2=3.0; QS=16 ;;
  *) echo "unknown $V"; exit 3 ;;
esac
NB="work/tau3_${V}_test_nb.npz"
if [ ! -f "$NB" ]; then
  echo "=== cache $V $(date -Iseconds) ==="
  $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
    --split test --k 512 --q_stride "$QS" --store-chunk 20000 --q-chunk 4096 \
    --stop_after_cache --cache "$NB" --out "work/tau3_${V}_scan.json" || exit 3
fi
for T in 30 3; do
  echo "=== tau3 $V tau_cp=$T $(date -Iseconds) ==="
  $PY code/knn/clean_eval.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" \
    --configs "${K}:${TAU}" --q_stride "$QS" --cp_g1 "$G1" --dr_g2 "$G2" --cp_tau "$T" --cp_beta 64 \
    --cp_mode std --cp_norm rowsum --arms both --label "${V}_taucp${T}" \
    --out "$OUT/${V}_TCompoundE_taucp${T}_test.json" || exit 3
done
echo "TASK5_${V}_DONE $(date -Iseconds)"
