#!/usr/bin/env bash
# Task 6 for one or two variants (Table 17).  Locked (K, tau, g1, g2) from the
# five-arm VALID-1 picks; GDELT uses the D-clean 1/16 subsample (31,546 q).
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/timing
mkdir -p "$OUT"
LIST="${1:-ICEWS14 ICEWS05-15 GDELT}"

conf() {
  case "$1" in
    ICEWS14)    D=data/ICEWS14;    RUN=runs/tcompounde_paper_ICEWS14_seed0;    K=256; TAU=0.05; G1=0.02; G2=0.3; QS=1;  TAG=ICEWS14 ;;
    ICEWS05-15) D=data/ICEWS05-15; RUN=runs/tcompounde_paper_ICEWS05-15_seed0; K=512; TAU=0.05; G1=0.02; G2=0.3; QS=1;  TAG=ICEWS05-15 ;;
    GDELT)      D=data/GDELT;      RUN=runs/tcompounde_paper_GDELTdclean_seed0; K=512; TAU=0.05; G1=5.0;  G2=3.0; QS=16; TAG=GDELT ;;
    *) echo "unknown $1"; exit 3 ;;
  esac
}

for V in $LIST; do
  conf "$V"
  [ -f "$RUN/best.pt" ] || { echo "[skip] $V (no ckpt)"; continue; }
  echo "=== timing $TAG k=$K tau=$TAU g1=$G1 g2=$G2 stride=$QS $(date -Iseconds) ==="
  $PY code/knn/timing_breakdown.py --data "$D" --runtime code/backbone --run "$RUN" \
    --split test --k "$K" --tau "$TAU" --g1 "$G1" --g2 "$G2" --q_stride "$QS" \
    --label "${TAG}_TCompoundE" --out "$OUT/${TAG}_TCompoundE.json" \
    || { echo "FAIL timing $V"; exit 3; }
done
echo TASK6B_DONE $(date -Iseconds)
