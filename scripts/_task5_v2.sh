#!/usr/bin/env bash
# Task 5, protocol-correct version (mirrors scripts/_remote_tau3.sh):
#   for tau_CP = 3 only, re-select (g_CP, g_DR) on VALID-1 from the 9x9 grid with
#   tau_CP frozen at 3, then evaluate TEST once with those picks.
# The tau_CP=30 column already exists (selected from the same grid with tau=30).
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/tau3
mkdir -p "$OUT" work
TAU=3
G1="0,0.5,1,2,5,12,20,40,80"
G2="0,1,3,8,20,40,80,160,320"

conf() {
  case "$1" in
    ICEWS14)    D=data/ICEWS14;    RUN=runs/tcompounde_paper_ICEWS14_seed0;    RANK=6000; K=256; TAUD=0.05; QS=1  ;;
    ICEWS05-15) D=data/ICEWS05-15; RUN=runs/tcompounde_paper_ICEWS05-15_seed0; RANK=8000; K=512; TAUD=0.05; QS=1  ;;
    GDELT)      D=data/GDELT;      RUN=runs/tcompounde_paper_GDELTdclean_seed0; RANK=6000; K=512; TAUD=0.05; QS=16 ;;
    *) echo "unknown $1"; exit 3 ;;
  esac
}

for V in "${@:-ICEWS14 ICEWS05-15 GDELT}"; do :; done
for V in ${VARS:-ICEWS14 ICEWS05-15 GDELT}; do
  conf "$V"
  NB_V="work/t5b_${V}_valid_nb.npz"
  NB_T="work/t5b_${V}_test_nb.npz"
  echo "=== tau3v2 $V valid cache $(date -Iseconds) ==="
  [ -f "$NB_V" ] || $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone \
    --run "$RUN" --split valid --k "$K" --q_stride "$QS" --store-chunk 20000 --q-chunk 4096 \
    --stop_after_cache --cache "$NB_V" --out "work/t5b_${V}_valid_scan.json" || exit 3
  echo "=== tau3v2 $V VALID grid (tau_cp=3) $(date -Iseconds) ==="
  $PY code/knn/clean_eval.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split valid --filter auto --nb "$NB_V" \
    --q_stride "$QS" --configs "${K}:${TAUD}" --cp_g1 "$G1" --dr_g2 "$G2" \
    --cp_tau "$TAU" --cp_beta 64 --cp_mode std --cp_norm rowsum --device cuda:0 \
    --label "${V}_taucp3" --out "$OUT/${V}_TCompoundE_taucp3_revalid.json" || exit 3
  rm -f "$NB_V" work/*.base.npz
  echo "=== tau3v2 $V TEST $(date -Iseconds) ==="
  [ -f "$NB_T" ] || $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone \
    --run "$RUN" --split test --k "$K" --q_stride "$QS" --store-chunk 20000 --q-chunk 4096 \
    --stop_after_cache --cache "$NB_T" --out "work/t5b_${V}_test_scan.json" || exit 3
  $PY code/knn/clean_eval.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split test --filter auto --nb "$NB_T" \
    --q_stride "$QS" --picks "$OUT/${V}_TCompoundE_taucp3_revalid.json" \
    --cp_tau "$TAU" --cp_beta 64 --device cuda:0 \
    --label "${V}_taucp3" --out "$OUT/${V}_TCompoundE_taucp3_test_v2.json" || exit 3
  rm -f "$NB_T" work/*.base.npz
  df -h / | tail -1
done

$PY - <<'PY'
import json
JOINT = {'ICEWS14': (256, 0.05), 'ICEWS05-15': (512, 0.05), 'GDELT': (512, 0.05)}
print('%-11s %-9s %-9s %-9s %s' % ('variant', 'tau30', 'tau3v2', 'delta', 'picked@tau3'))
for v, (k, tau) in JOINT.items():
    try:
        d30 = json.load(open(f'results/local/tce_paper/tau3/{v}_TCompoundE_taucp30_test.json'))
        d3 = json.load(open(f'results/local/tce_paper/tau3/{v}_TCompoundE_taucp3_test_v2.json'))
        a30 = max(a['all'] for a in d30['arms']['both'])
        a3 = max(a['all'] for a in d3['arms']['both'])
        best = max(d3['arms']['both'], key=lambda a: a['all'])
        print('%-11s %.6f %.6f %+.6f  k=%s g1=%s g2=%s' % (
            v, a30, a3, a3 - a30, best['k'], best['g1'], best['g2']))
    except FileNotFoundError as e:
        print(v, 'missing', e.filename)
PY
echo TAU3V2_DONE $(date -Iseconds)
