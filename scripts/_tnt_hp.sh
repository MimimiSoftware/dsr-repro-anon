#!/usr/bin/env bash
# Train + evaluate the TNTComplEx backbone (third backbone).
#
#   LIST="ICEWS14" SEEDS="0" bash scripts/_tnt_hp.sh          # capacity profile
#   LIST="ICEWS14_FID" SEEDS="0" bash scripts/_tnt_hp.sh      # phase F (fidelity)
#
# The *_FID variant is the authors' small configuration (rank 100, batch 1000,
# 200 epochs) used only to check the implementation reproduces their 0.620 on
# ICEWS14 before spending GPU on the full-scale runs.
set -u
cd /root/dsr || exit 3
PY="${PY:-python3}"
LIST="${LIST:-ICEWS14}"
SEEDS="${SEEDS:-0}"
OUT=results/local/paper_tnt
mkdir -p "$OUT" runs work

die() { echo "FAIL: $*"; exit 3; }

# data root: pubdata/GDELT is a symlink to data/GDELT_public, so the public split
# is reached by pointing --data at pubdata and keeping --dataset GDELT.
data_of() {
  case "$1" in
    ICEWS14|ICEWS14_FID|ICEWS05-15|GDELT_DCLEAN) echo data ;;
    GDELT_PUB)                                   echo pubdata ;;
    *) die "unknown variant $1" ;;
  esac
}

ds_of() {
  case "$1" in
    ICEWS14|ICEWS14_FID) echo ICEWS14 ;;
    ICEWS05-15)          echo ICEWS05-15 ;;
    *)                   echo GDELT ;;
  esac
}

stem_of() {
  case "$1" in
    ICEWS14)      echo tntcomplex_ICEWS14 ;;
    ICEWS14_FID)  echo tntcomplex_ICEWS14_fid ;;
    ICEWS05-15)   echo tntcomplex_ICEWS05-15 ;;
    GDELT_PUB)    echo tntcomplex_GDELTpub ;;
    GDELT_DCLEAN) echo tntcomplex_GDELTdclean ;;
  esac
}

prof_of() {
  case "$1" in
    *_FID) echo tnt_fid ;;
    *)     echo paper ;;
  esac
}

ep_of() {
  case "$1" in
    ICEWS14_FID)     echo 200 ;;
    ICEWS14)         echo 200 ;;
    ICEWS05-15)      echo 100 ;;
    *)               echo 50 ;;
  esac
}

# GDELT public split lives in pubdata/; make the link train_clean expects.
mkdir -p data
if [ -d pubdata/GDELT ] && [ ! -e data/GDELT_public ]; then
  ln -s ../pubdata/GDELT data/GDELT_public || die "symlink data/GDELT_public"
fi

for V in $LIST; do
  D=$(data_of "$V"); DS=$(ds_of "$V"); STEM=$(stem_of "$V")
  PROF=$(prof_of "$V"); EP="${EP:-$(ep_of "$V")}"
  [ -d "$D/$DS" ] || die "missing data dir $D/$DS"
  for S in $SEEDS; do
    RUN="runs/${STEM}_seed${S}"
    if [ ! -f "$RUN/best.pt" ]; then
      echo "=== train $V seed$S epoch<=$EP profile=$PROF $(date -Iseconds) ==="
      "$PY" code/backbone/train_clean.py \
        --data "$D" --dataset "$DS" --model TNTComplEx \
        --seed "$S" --out "$RUN" --hp-profile "$PROF" \
        --max-epochs "$EP" --min-epochs "$EP" --patience 999 --valid-every 5 \
        > "work/tnt_${V}_s${S}.log" 2>&1 || die "train $V seed$S"
    fi
    [ -f "$RUN/best.pt" ] || die "no best.pt for $V seed$S"
    [ -f "$OUT/${V}_s${S}_test.json" ] && continue
    echo "=== eval $V seed$S $(date -Iseconds) ==="
    "$PY" code/backbone/eval_test.py \
      --data "$D" --dataset "$DS" --run "$RUN" --split test \
      --out "$OUT/${V}_s${S}_test.json" > "work/tnt_eval_${V}_s${S}.log" 2>&1 \
      || die "eval $V seed$S"
    [ -f "$OUT/${V}_s${S}_test.json" ] || die "missing eval json $V seed$S"
    # the resumable snapshot is 0.4-1.3 GB and is not needed once TEST is written
    rm -f "$RUN/last.pt"
    head -c 400 "$OUT/${V}_s${S}_test.json"; echo
  done
done

echo "TNT_DONE $(date -Iseconds)"
