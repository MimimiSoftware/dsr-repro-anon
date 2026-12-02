#!/usr/bin/env bash
# Task 6: staged cost + peak memory for the retrained paper-HP TCompoundE seed0
# checkpoints (Table 17).  Locked (K, tau, g1, g2) come from the five-arm VALID-1 picks.
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/timing
mkdir -p "$OUT"

# <tag> <data dir> <run> <k> <tau> <g1> <g2> <stride>
COMBOS="
ICEWS14:data/ICEWS14:runs/tcompounde_paper_ICEWS14_seed0:256:0.05:0.02:0.3:1
ICEWS05-15:data/ICEWS05-15:runs/tcompounde_paper_ICEWS05-15_seed0:512:0.05:0.02:0.3:1
GDELT:data/GDELT:runs/tcompounde_paper_GDELTdclean_seed0:512:0.05:0.02:0.3:16
"
for C in ${COMBOS}; do
  TAG=$(echo "$C" | cut -d: -f1); D=$(echo "$C" | cut -d: -f2); RUN=$(echo "$C" | cut -d: -f3)
  K=$(echo "$C" | cut -d: -f4); TAU=$(echo "$C" | cut -d: -f5)
  G1=$(echo "$C" | cut -d: -f6); G2=$(echo "$C" | cut -d: -f7); ST=$(echo "$C" | cut -d: -f8)
  echo "=== timing ${TAG} k=${K} tau=${TAU} g1=${G1} g2=${G2} stride=${ST} $(date -Iseconds) ==="
  $PY code/knn/timing_breakdown.py --data "$D" --runtime code/backbone --run "$RUN" \
    --split test --k "$K" --tau "$TAU" --g1 "$G1" --g2 "$G2" --q_stride "$ST" \
    --label "${TAG}_TCompoundE" --out "$OUT/${TAG}_TCompoundE.json" \
    || { echo "FAIL timing $TAG"; exit 3; }
done
$PY - <<'PY'
import json, glob
for p in sorted(glob.glob('results/local/tce_paper/timing/*_TCompoundE.json')):
    d = json.load(open(p))
    print('%-14s n_q=%-7s build %6.2fs retrieve %7.2fs cp %5.2fs total %7.2fs ratio %.2fx peak %d MiB' % (
        p.split('/')[-1].replace('_TCompoundE.json', ''), d.get('n_q'),
        d.get('build_s', 0), d.get('retrieve_s', 0), d.get('cp_s', 0),
        d.get('total_s', 0), d.get('ratio_total_over_backbone', 0), d.get('peak_gpu_MiB', 0)))
PY
echo TASK6_DONE $(date -Iseconds)
