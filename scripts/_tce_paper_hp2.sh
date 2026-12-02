#!/usr/bin/env bash
# Retrain TCompoundE with the published per-dataset hyperparameters (README of
# github.com/nk-ruiying/TCompoundE) for all four rows we need, then evaluate TEST.
#
# v2 of _tce_paper_hp.sh: adds GDELT_DCLEAN / GDELT_PUB with run stems that match
# scripts/_remote_five_arms.sh (tcompounde_paper_GDELTpub / tcompounde_paper_GDELTdclean).
#
# Usage (from the repo root):
#   LIST="ICEWS14 ICEWS05-15 GDELT_DCLEAN GDELT_PUB" SEEDS="0 1 2" bash scripts/_tce_paper_hp2.sh
#   LIST=ICEWS14 SEEDS="0" bash scripts/_tce_paper_hp2.sh
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
SEEDS="${SEEDS:-0 1 2}"
LIST="${LIST:-ICEWS14 ICEWS05-15 GDELT_DCLEAN GDELT_PUB}"
KEEP_LAST="${KEEP_LAST:-0}"
OUTDIR=results/local/paper_hp
mkdir -p "$OUTDIR" work runs

if [ ! -e pubdata/GDELT ]; then
  mkdir -p pubdata
  ln -s ../data/GDELT_public pubdata/GDELT
fi
[ -d pubdata/GDELT ] || { echo "FAIL: pubdata/GDELT is not a directory"; exit 3; }

dir_of() { case "$1" in ICEWS14|ICEWS05-15|GDELT_DCLEAN) echo data ;; GDELT_PUB) echo pubdata ;; *) echo "" ;; esac; }
ds_of()  { case "$1" in GDELT_PUB|GDELT_DCLEAN) echo GDELT ;; *) echo "$1" ;; esac; }
ep_of()  { case "$1" in ICEWS14) echo 400 ;; ICEWS05-15) echo 100 ;; GDELT_PUB|GDELT_DCLEAN) echo 50 ;; *) echo "" ;; esac; }
stem_of(){ case "$1" in ICEWS14|ICEWS05-15) echo "tcompounde_paper_$1" ;; GDELT_PUB) echo tcompounde_paper_GDELTpub ;; GDELT_DCLEAN) echo tcompounde_paper_GDELTdclean ;; *) echo "" ;; esac; }

for V in $LIST; do
  EP="$(ep_of "$V")"; DR="$(dir_of "$V")"; DS="$(ds_of "$V")"; STEM="$(stem_of "$V")"
  [ -n "$EP" ] || { echo "FAIL: unknown variant $V"; exit 3; }
  for S in $SEEDS; do
    RUN="runs/${STEM}_seed${S}"
    if [ -f "$RUN/best.pt" ]; then
      echo "[skip-train] $RUN"
    else
      echo "=== train $V (dataset=$DS, data=$DR) seed$S max_epochs=$EP $(date -Iseconds) ==="
      "$PY" code/backbone/train_clean.py \
        --data "$DR" --dataset "$DS" --model TCompoundE --seed "$S" \
        --out "$RUN" --hp-profile paper \
        --max-epochs "$EP" --min-epochs "$EP" --patience 999 --valid-every 5 \
        || { echo "FAIL train $V seed$S"; exit 3; }
      [ -f "$RUN/best.pt" ] || { echo "FAIL: no best.pt for $V seed$S"; exit 3; }
      if [ "$KEEP_LAST" != "1" ]; then rm -f "$RUN/last.pt"; fi
    fi

    echo "=== eval $V seed$S $(date -Iseconds) ==="
    "$PY" code/backbone/eval_test.py \
      --data "$DR" --dataset "$DS" --run "$RUN" \
      --out "$OUTDIR/${V}_s${S}_test.json" \
      || { echo "FAIL eval $V seed$S"; exit 3; }
    [ -f "$OUTDIR/${V}_s${S}_test.json" ] || { echo "FAIL: no json for $V seed$S"; exit 3; }
  done
done

echo "TCE_PAPER2_DONE $(date -Iseconds)"
