#!/usr/bin/env bash
# Paired ablation on TEST: hold k / tau / gamma_DR at the joint pick, set gamma_CP = 0.
# Usage: bash scripts/_iso_test.sh <VARIANT> "<SEEDS>"
set -u
cd /root/dsr || exit 1
VARIANT=${1:?variant}
SEEDS=${2:-0 1 2}
SC=${STORE_CHUNK:-20000}

case "$VARIANT" in
  ICEWS14)          D=data/ICEWS14;      STEM=tcompounde_paper_ICEWS14;      R=6000; BB=TCompoundE ;;
  ICEWS05-15)       D=data/ICEWS05-15;   STEM=tcompounde_paper_ICEWS05-15;   R=8000; BB=TCompoundE ;;
  GDELT_DCLEAN)     D=data/GDELT;        STEM=tcompounde_paper_GDELTdclean;  R=6000; BB=TCompoundE ;;
  GDELT_PUB)        D=data/GDELT_public; STEM=tcompounde_paper_GDELTpub;     R=6000; BB=TCompoundE ;;
  TNT_ICEWS14)      D=data/ICEWS14;      STEM=tntcomplex_ICEWS14;           R=6000; BB=TNTComplEx ;;
  TNT_ICEWS05-15)   D=data/ICEWS05-15;   STEM=tntcomplex_ICEWS05-15;        R=8000; BB=TNTComplEx ;;
  TNT_GDELT_DCLEAN) D=data/GDELT;        STEM=tntcomplex_GDELTdclean;       R=6000; BB=TNTComplEx ;;
  TNT_GDELT_PUB)    D=data/GDELT_public; STEM=tntcomplex_GDELTpub;          R=6000; BB=TNTComplEx ;;
  *) echo "BAD_VARIANT $VARIANT"; exit 2 ;;
esac

for S in $SEEDS; do
  TAG=${VARIANT}_s${S}
  OUT=results/local/tce_paper/iso_${TAG}.json
  if [ -f "$OUT" ]; then echo "[skip] $TAG"; continue; fi
  read -r K TAU G2 <<<"$(python3 - "$VARIANT" "$S" <<'PY'
import json,sys
v,s=sys.argv[1],sys.argv[2]
d=json.load(open('results/local/tce_paper/%s_s%s_valid.json'%(v,s)))
p=d['picks']['both']
print(p['k'],p['tau'],p['g2'])
PY
)"
  echo "=== iso $TAG  k=$K tau=$TAU gamma_CP=0 gamma_DR=$G2  $(date -Iseconds)"
  NB=work/iso_${TAG}_nb.npz
  python3 code/knn/dense_knn_gpu.py --data "$D" --runtime code/backbone \
    --run "runs/${STEM}_seed${S}" --split test --k 512 --q_stride 1 \
    --store-chunk "$SC" --q-chunk 4096 --stop_after_cache \
    --cache "$NB" --out "work/iso_${TAG}_scan.json" || { echo "[fail] cache $TAG"; exit 3; }
  [ -f "$NB" ] || { echo "[fail] nb missing $TAG"; exit 3; }
  python3 code/knn/clean_eval.py --data "$D" --runtime code/backbone \
    --run "runs/${STEM}_seed${S}" --backbone "$BB" --rank "$R" --split test \
    --nb "$NB" --configs "${K}:${TAU}" --cp_g1 0 --dr_g2 "$G2" --arms both \
    --cp_tau 30 --cp_beta 64 --cp_mode std --cp_norm rowsum --chunk 2048 \
    --label "iso_${TAG}" --out "$OUT" || { echo "[fail] eval $TAG"; exit 3; }
  [ -f "$OUT" ] || { echo "[fail] out missing $TAG"; exit 3; }
  rm -f "$NB" "work/iso_${TAG}_scan.json" "work/iso_${TAG}_scan.base.npz"
  echo "[done] $TAG $(date -Iseconds)"
done
echo ISO_TEST_DONE_$VARIANT
