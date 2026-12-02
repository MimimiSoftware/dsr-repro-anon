#!/usr/bin/env bash
# Task 5: tau_CP = 3 vs the untuned 30 on the retrained paper-HP TCompoundE seed0
# backbones (Table 12b).  Both settings are run on the *same* neighbour cache so the
# two columns of the table are subtractable.
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/tau3
mkdir -p "$OUT" work/nb
G1="0,0.002,0.005,0.02,0.1,0.5,2,5"
G2="0,0.1,0.2,0.3,1,3,10,40"

# <tag> <dataset dir> <run> <rank> <k> <tau_dr> <stride>
COMBOS="
ICEWS14:data/ICEWS14:runs/tcompounde_paper_ICEWS14_seed0:6000:256:0.05:1
ICEWS05-15:data/ICEWS05-15:runs/tcompounde_paper_ICEWS05-15_seed0:8000:512:0.05:1
GDELT:data/GDELT:runs/tcompounde_paper_GDELTdclean_seed0:6000:512:0.05:16
"

for C in ${COMBOS}; do
  TAG=$(echo "$C" | cut -d: -f1)
  D=$(echo "$C" | cut -d: -f2)
  RUN=$(echo "$C" | cut -d: -f3)
  RK=$(echo "$C" | cut -d: -f4)
  K=$(echo "$C" | cut -d: -f5)
  TAUD=$(echo "$C" | cut -d: -f6)
  ST=$(echo "$C" | cut -d: -f7)
  echo "=== ${TAG} k=${K} tau_dr=${TAUD} stride=${ST} $(date -Iseconds) ==="

  NBT="work/nb/t5_${TAG}_test.npz"
  if [ ! -f "$NBT" ]; then
    $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
      --split test --k "$K" --q_stride "$ST" --store-chunk 20000 --q-chunk 4096 \
      --stop_after_cache --cache "$NBT" --out "work/nb/t5_${TAG}_test_scan.json" \
      || { echo "FAIL cache $TAG"; exit 3; }
  fi

  for TAUCP in 30 3; do
    echo "--- ${TAG} tau_cp=${TAUCP} $(date -Iseconds) ---"
    $PY code/knn/clean_eval.py --data "$D" --runtime code/backbone --run "$RUN" \
      --backbone TCompoundE --rank "$RK" --split test --nb "$NBT" --q_stride "$ST" \
      --configs "${K}:${TAUD}" --cp_g1 "$G1" --dr_g2 "$G2" \
      --cp_tau "$TAUCP" --cp_beta 64 --cp_mode std --cp_norm rowsum \
      --label "${TAG}_TCompoundE_taucp${TAUCP}" \
      --out "$OUT/${TAG}_TCompoundE_taucp${TAUCP}_test.json" \
      || { echo "FAIL eval $TAG tau${TAUCP}"; exit 3; }
    head -c 220 "$OUT/${TAG}_TCompoundE_taucp${TAUCP}_test.json"; echo
  done
  rm -f "$NBT"
done

$PY - <<'PY'
import json, glob, os
rows = []
for p in sorted(glob.glob('results/local/tce_paper/tau3/*_test.json')):
    d = json.load(open(p))
    name = os.path.basename(p).replace('_test.json', '')
    a = d['arms']
    def m(arm, g1=None):
        for c in a[arm]:
            if g1 is None or abs(c.get('g1', -1) - g1) < 1e-12:
                return c['all']
        return None
    # the picked joint cell and the CP-off cell at the same (k,tau,g2)
    joint = max(a['both'], key=lambda c: c['v1'])
    off = [c for c in a['both'] if abs(c['g1']) < 1e-12 and abs(c['g2'] - joint['g2']) < 1e-12]
    rows.append(dict(name=name, base=d['base']['all'], joint=joint['all'],
                     joint_cfg={k: joint[k] for k in ('k', 'tau', 'g1', 'g2')},
                     cp_off=off[0]['all'] if off else None,
                     cp_marginal=(joint['all'] - off[0]['all']) if off else None,
                     n_q=d.get('n_q')))
json.dump(rows, open('results/local/tce_paper/tau3/tau3_summary.json', 'w'), indent=1)
for r in rows:
    print('%-40s base %.6f joint %.6f cp_off %s marginal %s' %
          (r['name'], r['base'], r['joint'],
           ('%.6f' % r['cp_off']) if r['cp_off'] else '-',
           ('%+0.6f' % r['cp_marginal']) if r['cp_marginal'] is not None else '-'))
PY
echo TASK5_DONE $(date -Iseconds)
