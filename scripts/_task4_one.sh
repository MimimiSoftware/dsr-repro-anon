#!/usr/bin/env bash
# Task 4 for a single variant: tie rules (Table 14) + zero rate + residual-vs-interpolation (Table 15)
set -u
cd /root/dsr || exit 3
V="${1:?usage: _task4_one.sh <ICEWS14|ICEWS05-15>}"
PY=python3
OUT=results/local/tce_paper/review
mkdir -p "$OUT" work
case "$V" in
  ICEWS14)    D=data/ICEWS14;    RUN=runs/tcompounde_paper_ICEWS14_seed0;    RANK=6000; K=256; TAU=0.05; G1=0.02; G2=0.3 ;;
  ICEWS05-15) D=data/ICEWS05-15; RUN=runs/tcompounde_paper_ICEWS05-15_seed0; RANK=8000; K=512; TAU=0.05; G1=0.02; G2=0.3 ;;
  *) echo "unknown $V"; exit 3 ;;
esac
CFG="128:0.05,256:0.05,512:0.05,128:0.1,256:0.1,512:0.1"
NB="work/rv_${V}_test_nb.npz"
if [ ! -f "$NB" ]; then
  echo "=== cache $V $(date -Iseconds) ==="
  $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
    --split test --k 512 --q_stride 1 --store-chunk 20000 --q-chunk 4096 \
    --stop_after_cache --cache "$NB" --out "work/rv_${V}_scan.json" || exit 3
fi
grep -q "$NB" "$OUT/nb_sha256_tce.txt" 2>/dev/null || printf '%s  %s\n' "$(sha256sum "$NB" | cut -d' ' -f1)" "$NB" >> "$OUT/nb_sha256_tce.txt"
echo "=== tie $V $(date -Iseconds) ==="
$PY scripts/tie_rules.py --data "$D" --runtime code/backbone --run "$RUN" \
  --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" \
  --configs "$CFG" --g1 "$G1" --g2 "$G2" \
  --label "${V}_TCompoundE" --out "$OUT/tie_${V}_TCE.json" || exit 3
echo "=== zero $V $(date -Iseconds) ==="
$PY scripts/tie_zero_rate.py --data "$D" --split test --nb "$NB" --k "$K" \
  --label "${V}_TCompoundE" --out "$OUT/zero_${V}_TCE.json" || exit 3
echo "=== form $V $(date -Iseconds) ==="
$PY scripts/form_compare_main.py --data "$D" --runtime code/backbone --run "$RUN" \
  --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" --k "$K" --tau "$TAU" \
  --label "${V}_TCompoundE" --out "$OUT/form_${V}_TCE.json" || exit 3
echo "TASK4_${V}_DONE $(date -Iseconds)"