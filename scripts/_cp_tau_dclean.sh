#!/usr/bin/env bash
# D-clean counterpart of the CP time-kernel ablation in the paper (Figure 5b / Table 12a).
# The published version used the PUBLIC GDELT 1/64 subsample, which contains the 25.36%
# exact train-test duplicates; this rerun uses the fact-disjoint D-clean split.
set -u
cd /root/dsr || exit 1
PY=python3
OUT=results/local/review
mkdir -p "$OUT"
VARS="tau_inf:1e9:64,tau90:90:64,tau30:30:64,tau10:10:64,tau5:5:64,tau3:3:64,tau2:2:64,tau1:1:64"
G1="0,0.002,0.005,0.02,0.1,0.5,2,5"

for SP in valid test; do
  echo "=== cptau dclean $SP $(date -Iseconds) ==="
  $PY code/knn/cp_only.py \
    --data data/GDELT --runtime code/backbone \
    --run runs/TeRDy_GDELT_seed0 --backbone TeRDy --rank 6000 \
    --split "$SP" --q_stride 16 \
    --variants "$VARS" --g1 "$G1" \
    --label "GDELT_dclean_TeRDy_${SP}_cptau" \
    --out "$OUT/cptau_dclean_${SP}.json" || { echo "FAIL $SP"; exit 3; }
  [ -f "$OUT/cptau_dclean_${SP}.json" ] || { echo "NO_JSON $SP"; exit 3; }
done

$PY - <<'PY'
import json
v = json.load(open('results/local/review/cptau_dclean_valid.json'))
t = json.load(open('results/local/review/cptau_dclean_test.json'))
print('base valid %.6f test %.6f' % (v['base']['all'], t['base']['all']))
rows = []
for rec in v['variants']:
    name = rec['name']; tau = rec['cp_tau']
    pick = rec['pick']
    g = pick['g1']
    # find the same variant and g1 on TEST
    trec = [r for r in t['variants'] if r['name'] == name][0]
    cell = [c for c in trec['grid'] if abs(c['g1'] - g) < 1e-12][0]
    rows.append((name, tau, g, pick['v1'], cell['all'], cell['all'] - t['base']['all']))
print('%-9s %-8s %-6s %-9s %-9s %s' % ('variant', 'tau', 'g1', 'V1', 'TEST', 'gain'))
for r in rows:
    print('%-9s %-8g %-6g %-9.4f %-9.6f %+0.6f' % r)
json.dump(rows, open('results/local/review/cptau_dclean_summary.json', 'w'), indent=1)
PY
echo "CPTAU_DCLEAN_DONE $(date -Iseconds)"
