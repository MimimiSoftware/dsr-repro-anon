#!/usr/bin/env bash
# Table 12(a) / Figure 5(b): the D-clean tau_CP x beta sweep for one extra seed.
# Same 12 variants and protocol as the seed0 run, only the checkpoint changes.
#   SEED=1 bash scripts/_cptau2_seed.sh
set -u
cd /root/dsr || exit 3
SEED="${SEED:-1}"
PY=python3
OUT=results/local/review
mkdir -p "$OUT"
RUN="runs/TeRDy_GDELT_seed${SEED}"
[ -f "$RUN/best.pt" ] || { echo "FAIL missing $RUN/best.pt"; exit 3; }
VARS="tauinf_b0:1e9:0,tauinf_b64:1e9:64,tau30_b0:30:0,tau30_b8:30:8,tau30_b256:30:256,tau30_b64:30:64,tau90_b64:90:64,tau10_b64:10:64,tau5_b64:5:64,tau3_b64:3:64,tau2_b64:2:64,tau1_b64:1:64"
G1="0,0.002,0.005,0.02,0.1,0.5,2,5"
for SP in valid test; do
  echo "=== cptau2 seed$SEED $SP $(date -Iseconds) ==="
  $PY code/knn/cp_only.py --data data/GDELT --runtime code/backbone \
    --run "$RUN" --backbone TeRDy --rank 6000 \
    --split "$SP" --q_stride 16 --variants "$VARS" --g1 "$G1" \
    --label "GDELT_dclean_TeRDy_s${SEED}_${SP}_cptau2" \
    --out "$OUT/cptau2_dclean_s${SEED}_${SP}.json" || { echo "FAIL $SP"; exit 3; }
done
$PY - <<PY
import json
s="$SEED"
v=json.load(open('results/local/review/cptau2_dclean_s%s_valid.json' % s))
t=json.load(open('results/local/review/cptau2_dclean_s%s_test.json' % s))
bv=v['base']['all']; bt=t['base']['all']
rows=[]
for rv in v['variants']:
    cells=sorted(rv['grid'], key=lambda c:-c['v1']); g=cells[0]['g1']
    rt=[r for r in t['variants'] if r['name']==rv['name']][0]
    cell=[c for c in rt['grid'] if abs(c['g1']-g)<1e-12][0]
    rows.append(dict(name=rv['name'],tau=rv['cp_tau'],beta=rv['cp_beta'],g1=g,
                     test=cell['all'],gain=cell['all']-bt))
json.dump(dict(seed=int(s),base_valid=bv,base_test=bt,rows=rows),
          open('results/local/review/cptau2_dclean_s%s_summary.json' % s,'w'), indent=1)
print('seed %s base valid %.6f test %.6f' % (s,bv,bt))
for r in rows:
    print('  %-12s tau=%-9g beta=%-5g g1=%-5g TEST=%.6f gain=%+0.6f' % (r['name'],r['tau'],r['beta'],r['g1'],r['test'],r['gain']))
PY
echo "CPTAU2_S${SEED}_DONE $(date -Iseconds)"
