#!/usr/bin/env bash
# Re-run ONLY the tie-rule and zero-rate tables with the arguments the paper's
# protocol actually needs:
#   * tie_rules.py uses configs[0] for the fused DSR scores, so the JOINT (K, tau)
#     must come first -- the previous run passed 128:0.05 first and produced
#     0.696710 (ICEWS05-15) / a wrong ICEWS14 value instead of the locked config.
#   * tie_zero_rate.py must use the PURE-RETRIEVAL K (=128), not the joint K.
# form_ICEWS*_TCE.json is unaffected (its --k/--tau were already the joint ones).
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/review
mkdir -p "$OUT" work

run_one() {
  V="$1"; D="$2"; RUN="$3"; RANK="$4"; JOINT="$5"
  NB="work/rv_${V}_test_nb.npz"
  if [ ! -f "$NB" ]; then
    echo "=== cache $V $(date -Iseconds) ==="
    $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
      --split test --k 512 --q_stride 1 --store-chunk 20000 --q-chunk 4096 \
      --stop_after_cache --cache "$NB" --out "work/rv_${V}_scan.json" || return 3
  fi
  echo "=== tie $V configs=$JOINT,128:0.1 $(date -Iseconds) ==="
  $PY scripts/tie_rules.py --data "$D" --runtime code/backbone --run "$RUN" \
    --backbone TCompoundE --rank "$RANK" --split test --nb "$NB" \
    --configs "${JOINT},128:0.1" --g1 0.02 --g2 0.3 \
    --label "${V}_TCompoundE" --out "$OUT/tie_${V}_TCE.json" || return 3
  echo "=== zero $V k=128 $(date -Iseconds) ==="
  $PY scripts/tie_zero_rate.py --data "$D" --split test --nb "$NB" --k 128 \
    --label "${V}_TCompoundE" --out "$OUT/zero_${V}_TCE.json" || return 3
}

run_one ICEWS14 data/ICEWS14 runs/tcompounde_paper_ICEWS14_seed0 6000 "256:0.05" || echo "[warn] ICEWS14"
run_one ICEWS05-15 data/ICEWS05-15 runs/tcompounde_paper_ICEWS05-15_seed0 8000 "512:0.05" || echo "[warn] ICEWS05-15"

$PY - <<'PY'
import glob, json
for p in sorted(glob.glob('results/local/tce_paper/review/tie_*_TCE.json')):
    d = json.load(open(p))
    b, f = d['backbone_mrr'], d['fused_mrr']
    print('%-28s bb %.6f/%.6f/%.6f | fused %.6f/%.6f/%.6f' % (
        p.split('/')[-1], b['opt'], b['avg'], b['pes'], f['opt'], f['avg'], f['pes']))
for p in sorted(glob.glob('results/local/tce_paper/review/zero_*_TCE.json')):
    d = json.load(open(p))
    print('%-28s zero_vote %d / %d = %.5f' % (
        p.split('/')[-1], d['zero_vote'], d['n_q'], d['zero_vote_rate']))
PY
echo TIE_ZERO_FIX_DONE $(date -Iseconds)
