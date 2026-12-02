#!/usr/bin/env bash
# Task 7: channel-agreement buckets (Table 19 lower half) on the retrained
# paper-HP TCompoundE.  Needs a test-set neighbour cache per (dataset, seed) to get
# the top-1 neighbour; k=8 is enough and much cheaper than the five-arm k=512.
#   bash _task7_agreement.sh "ICEWS14 GDELT_DCLEAN" "0 1 2"
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/agreement
mkdir -p "$OUT" work
LIST="${1:-ICEWS14 ICEWS05-15 GDELT_DCLEAN}"
SEEDS="${2:-0 1 2}"

conf() {
  case "$1" in
    ICEWS14)      D=data/ICEWS14;    DS=ICEWS14;    RANK=6000; QS=1;  STEM=tcompounde_paper_ICEWS14;      BB=TCompoundE ;;
    ICEWS05-15)   D=data/ICEWS05-15; DS=ICEWS05-15; RANK=8000; QS=1;  STEM=tcompounde_paper_ICEWS05-15;   BB=TCompoundE ;;
    GDELT_DCLEAN) D=data/GDELT;      DS=GDELT;      RANK=6000; QS=1;  STEM=tcompounde_paper_GDELTdclean; BB=TCompoundE ;;
    *) echo "unknown variant $1"; exit 3 ;;
  esac
}

for V in $LIST; do
  conf "$V"
  for S in $SEEDS; do
    RUN="runs/${STEM}_seed${S}"
    [ -f "$RUN/best.pt" ] || { echo "[skip] $V seed$S (no ckpt)"; continue; }
    NB="work/agr_${V}_s${S}_nb.npz"
    if [ ! -f "$NB" ]; then
      echo "=== cache $V seed$S $(date -Iseconds) ==="
      $PY code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone --run "$RUN" \
        --split test --k 8 --q_stride "$QS" --store-chunk 20000 --q-chunk 4096 \
        --stop_after_cache --cache "$NB" --out "work/agr_${V}_s${S}_scan.json" \
        || { echo "FAIL cache $V seed$S"; exit 3; }
    fi
    echo "=== agreement $V seed$S $(date -Iseconds) ==="
    $PY scripts/agreement_from_nb.py --ds "$DS" --bb "$BB" \
      --suffix "$( [ "$S" = 0 ] && echo '' || echo "_s$S" )" \
      --nb "$NB" --dump "results/local/tce_paper/${V}_s${S}_test_ranks.npz" \
      --combo "$V" --out "$OUT/${V}_s${S}.json" || { echo "FAIL agreement $V seed$S"; exit 3; }
    rm -f "$NB"   # caches are ~40 MB (ICEWS) to 1 GB (GDELT); keep the disk free
  done
done

$PY - <<'PY'
import glob, json, statistics as st, os
out = {}
for p in sorted(glob.glob('results/local/tce_paper/agreement/*.json')):
    d = json.load(open(p))
    out.setdefault(d['combo'], []).append(d)
summary = {}
for combo, rows in out.items():
    buckets = {}
    for b in rows[0]['buckets']:
        vals = [r['buckets'][b] for r in rows if b in r.get('buckets', {})]
        if not vals:
            continue
        buckets[b] = dict(
            n=vals[0]['n'], share=vals[0]['share'],
            cp=st.mean(v['cp'] for v in vals), dr=st.mean(v['dr'] for v in vals),
            both=st.mean(v['both'] for v in vals),
            both_minus_dr=st.mean(v['both_minus_dr'] for v in vals), seeds=len(vals))
    summary[combo] = dict(n_seeds=len(rows), buckets=buckets)
    print(combo, 'seeds', len(rows))
    for b, v in buckets.items():
        print('   %-10s n=%-7d share=%.3f cp %.4f dr %.4f both %.4f d=%+0.6f' %
              (b, v['n'], v['share'], v['cp'], v['dr'], v['both'], v['both_minus_dr']))
json.dump(summary, open('results/local/tce_paper/agreement_3seed.json', 'w'), indent=1)
print('wrote agreement_3seed.json')
PY
echo TASK7_DONE $(date -Iseconds)
