#!/usr/bin/env bash
# Table 17 (staged cost) on the retrained paper-HP TCompoundE checkpoints.
# Uses timing_stream.py, which is the implementation the previously published
# Table 17 rows came from ("streaming": true, store never materialised) — the
# non-streaming timing_breakdown.py needs 24-110 GB for the key matrix at these
# ranks and gets OOM-killed.
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper/timing
mkdir -p "$OUT" work

conf() {
  case "$1" in
    ICEWS14)    D=data/ICEWS14;    RUN=runs/tcompounde_paper_ICEWS14_seed0;    K=256; TAUD=0.05; G1=0.02; G2=0.3; QS=1;  TAG=ICEWS14 ;;
    ICEWS05-15) D=data/ICEWS05-15; RUN=runs/tcompounde_paper_ICEWS05-15_seed0; K=512; TAUD=0.05; G1=0.02; G2=0.3; QS=1;  TAG=ICEWS05-15 ;;
    GDELT)      D=data/GDELT;      RUN=runs/tcompounde_paper_GDELTdclean_seed0; K=512; TAUD=0.05; G1=5.0;  G2=3.0; QS=16; TAG=GDELT ;;
    *) echo "unknown $1"; exit 3 ;;
  esac
}

for V in ${VARS:-ICEWS14 ICEWS05-15 GDELT}; do
  conf "$V"
  echo "=== timing_stream $TAG k=$K tau=$TAUD g1=$G1 g2=$G2 stride=$QS $(date -Iseconds) ==="
  $PY code/knn/timing_stream.py --data "$D" --runtime code/backbone --run "$RUN" \
    --split test --k "$K" --tau "$TAUD" --g1 "$G1" --g2 "$G2" --q_stride "$QS" \
    --store-chunk 20000 --q-chunk 512 --label "${TAG}_TCompoundE" \
    --out "$OUT/${TAG}_TCompoundE_stream.json" || { echo "FAIL $TAG"; continue; }
  rm -f work/*.base.npz
  df -h / | tail -1
done

$PY - <<'PY'
import json, glob
print('%-13s %-8s %-9s %-9s %-9s %-9s %-9s %-8s %s' % (
    'variant', 'n_q', 'build', 'backbone', 'retrieve', 'cp', 'fuse', 'total', 'peak MiB'))
for p in sorted(glob.glob('results/local/tce_paper/timing/*_stream.json')):
    d = json.load(open(p))
    print('%-13s %-8s %-9s %-9s %-9s %-9s %-9s %-8s %s' % (
        d['label'], d['n_q'], d.get('build_s'), d.get('backbone_s'), d.get('retrieve_s'),
        d.get('cp_s'), d.get('fuse_eval_s'), d.get('total_s'), d.get('peak_gpu_MiB')))
PY
echo TIMING_STREAM_DONE $(date -Iseconds)
