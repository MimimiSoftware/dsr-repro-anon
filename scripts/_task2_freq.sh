#!/usr/bin/env bash
# Task 2: CP history-kernel ablation (Table 5) on the retrained paper-HP TCompoundE.
# Four variants x 3 seeds x 3 datasets; g1 picked on VALID-1, TEST re-uses the pick.
#   bash _task2_freq.sh "ICEWS14 GDELT_DCLEAN" "0 1 2"
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/freq
mkdir -p "$OUT"
LIST="${1:-ICEWS14 ICEWS05-15 GDELT_DCLEAN}"
SEEDS="${2:-0 1 2}"
VARS="cp_default:30:64,cp_flat:1e9:0,cp_flat_beta:1e9:64,cp_notime_bonus_off:30:0"
G1="0,0.002,0.005,0.02,0.1,0.5,2,5,12,20,40,80"

conf() {
  case "$1" in
    ICEWS14)      D=data/ICEWS14;    RANK=6000; QS=1;  STEM=tcompounde_paper_ICEWS14 ;;
    ICEWS05-15)   D=data/ICEWS05-15; RANK=8000; QS=1;  STEM=tcompounde_paper_ICEWS05-15 ;;
    GDELT_DCLEAN) D=data/GDELT;      RANK=6000; QS=16; STEM=tcompounde_paper_GDELTdclean ;;
    *) echo "unknown variant $1"; exit 3 ;;
  esac
}

for V in $LIST; do
  conf "$V"
  for S in $SEEDS; do
    RUN="runs/${STEM}_seed${S}"
    [ -f "$RUN/best.pt" ] || { echo "[skip] $V seed$S (no ckpt)"; continue; }
    for SP in valid test; do
      echo "=== freq $V seed$S $SP $(date -Iseconds) ==="
      $PY code/knn/cp_only.py --data "$D" --runtime code/backbone --run "$RUN" \
        --backbone TCompoundE --rank "$RANK" --split "$SP" --filter auto --q_stride "$QS" \
        --variants "$VARS" --g1 "$G1" \
        --label "freq_$V" --out "$OUT/${V}_s${S}_${SP}.json" || { echo "FAIL $V seed$S $SP"; exit 3; }
    done
  done
done

$PY - <<'PY'
import glob, json, os, statistics as st
OUT = 'results/local/tce_paper/freq'
VARIANTS = ['cp_default', 'cp_flat', 'cp_flat_beta', 'cp_notime_bonus_off']
summary = {}
for V in ['ICEWS14', 'ICEWS05-15', 'GDELT_DCLEAN']:
    vs = sorted(glob.glob(f'{OUT}/{V}_s*_valid.json'))
    if not vs:
        continue
    bases, per = [], {v: [] for v in VARIANTS}
    for vp in vs:
        tp = vp.replace('_valid.json', '_test.json')
        if not os.path.exists(tp):
            continue
        v, t = json.load(open(vp)), json.load(open(tp))
        bases.append(t['base']['all'])
        for rv in v['variants']:
            name = rv['name'].split(':')[0]
            cells = sorted(rv['grid'], key=lambda c: -c['v1'])
            g1 = cells[0]['g1']
            rt = [r for r in t['variants'] if r['name'] == rv['name']][0]
            cell = [c for c in rt['grid'] if abs(c['g1'] - g1) < 1e-12][0]
            per[name].append(cell['all'] - t['base']['all'])
    if not bases:
        continue
    summary[V] = dict(n_seeds=len(bases), base_mean=st.mean(bases),
                      variants={k: dict(mean=st.mean(v), sd=(st.stdev(v) if len(v) > 1 else 0.0), n=len(v))
                                for k, v in per.items() if v})
    print(f"{V}: base {st.mean(bases):.6f} over {len(bases)} seeds")
    for k, d in summary[V]['variants'].items():
        print(f"   {k:<20} {d['mean']:+.6f} +- {d['sd']:.6f}")
json.dump(summary, open('results/local/tce_paper/freq_3seed_summary.json', 'w'), indent=1)
print('wrote freq_3seed_summary.json')
PY
echo TASK2_DONE $(date -Iseconds)
