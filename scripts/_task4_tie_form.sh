#!/usr/bin/env bash
# Task 4: tie-rule sensitivity (Table 14) and residual-vs-probability-interpolation
# (Table 15 / Figure 5a) on the retrained paper-HP TCompoundE seed0 checkpoints.
# Builds the TEST neighbour cache once per dataset and reuses it for both scripts.
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/review
mkdir -p "$OUT" work
KMAX=512

run_one() {
  V="$1"; D="$2"; DS="$3"; RUN="$4"; RANK="$5"; CFG="$6"; G1="$7"; G2="$8"; K="$9"; TAU="${10}"
  NB="work/rv_${V}_test_nb.npz"
  echo "=== $V cache $(date -Iseconds) ==="
  if [ ! -f "$NB" ]; then
    $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
      --split test --k "$KMAX" --q_stride 1 --store-chunk 20000 --q-chunk 4096 \
      --stop_after_cache --cache "$NB" --out "work/rv_${V}_scan.json" || { echo "FAIL cache $V"; return 3; }
  fi
  SHA=$(sha256sum "$NB" | cut -d' ' -f1)
  echo "=== $V tie $(date -Iseconds) ==="
  $PY scripts/tie_rules.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" \
    --configs "$CFG" --g1 "$G1" --g2 "$G2" \
    --label "${V}_TCompoundE" --out "$OUT/tie_${V}_TCE.json" || { echo "FAIL tie $V"; return 3; }
  echo "=== $V zero $(date -Iseconds) ==="
  $PY scripts/tie_zero_rate.py --data "$D" --split test --nb "$NB" --k "$K" \
    --label "${V}_TCompoundE" --out "$OUT/zero_${V}_TCE.json" || { echo "FAIL zero $V"; return 3; }
  echo "=== $V form $(date -Iseconds) ==="
  $PY scripts/form_compare_main.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" \
    --k "$K" --tau "$TAU" --label "${V}_TCompoundE" \
    --out "$OUT/form_${V}_TCE.json" || { echo "FAIL form $V"; return 3; }
  printf '%s  %s\n' "$SHA" "$NB" >> "$OUT/nb_sha256_tce.txt"
  echo "=== $V done $(date -Iseconds) ==="
}

# ICEWS14 seed0: joint 256:0.05 g1=0.02 g2=0.3 ; pure 128:0.1
run_one ICEWS14 data/ICEWS14 ICEWS14 runs/tcompounde_paper_ICEWS14_seed0 6000 \
        "128:0.05,256:0.05,512:0.05,128:0.1,256:0.1,512:0.1" 0.02 0.3 256 0.05
# ICEWS05-15 seed0: joint 512:0.05 g1=0.02 g2=0.3
run_one ICEWS05-15 data/ICEWS05-15 ICEWS05-15 runs/tcompounde_paper_ICEWS05-15_seed0 8000 \
        "128:0.05,256:0.05,512:0.05,128:0.1,256:0.1,512:0.1" 0.02 0.3 512 0.05

echo TASK4_DONE $(date -Iseconds)
