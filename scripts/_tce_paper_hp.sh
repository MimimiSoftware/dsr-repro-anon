#!/usr/bin/env bash
# Retrain TCompoundE with the per-dataset hyperparameters published in its own README
# (github.com/nk-ruiying/TCompoundE, section "Reproducing results of TCompoundE"),
# then evaluate TEST with the literature filter protocol (train+valid+test).
#
# Why: every earlier TCompoundE checkpoint in this project used one fixed capacity
# preset (rank 2000, lr 0.1, batch 1000, lambda_u=lambda_tau=0.005). Those rows are
# NOT comparable with the published TCompoundE numbers; this script produces the
# comparable ones.
#
# Usage (on the GPU box, from the repo root):
#   bash scripts/_tce_paper_hp.sh                     # all 3 datasets x seeds 0,1,2
#   DS_LIST=ICEWS14 SEEDS="0" bash scripts/_tce_paper_hp.sh
#   KEEP_LAST=1 bash scripts/_tce_paper_hp.sh         # keep last.pt (disk heavy)
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
SEEDS="${SEEDS:-0 1 2}"
DS_LIST="${DS_LIST:-ICEWS14 ICEWS05-15 GDELT}"
KEEP_LAST="${KEEP_LAST:-0}"
OUTDIR=results/local/paper_hp
mkdir -p "$OUTDIR" work

# GDELT must use the public (non-deduplicated) split: the published number is on it,
# and its row counts equal the ones shipped in src_data/GDELT of the official repo.
if [ ! -e pubdata/GDELT ]; then
  mkdir -p pubdata
  ln -s ../data/GDELT_public pubdata/GDELT
fi
[ -d pubdata/GDELT ] || { echo "FAIL: pubdata/GDELT is not a directory"; exit 3; }

epochs_for() { case "$1" in ICEWS14) echo 400 ;; ICEWS05-15) echo 100 ;; GDELT) echo 50 ;; *) echo "" ;; esac; }
data_for()   { case "$1" in GDELT) echo pubdata ;; *) echo data ;; esac; }

for DS in $DS_LIST; do
  EP="$(epochs_for "$DS")"; DR="$(data_for "$DS")"
  [ -n "$EP" ] || { echo "FAIL: unknown dataset $DS"; exit 3; }
  for S in $SEEDS; do
    RUN="runs/tcompounde_paper_${DS}_seed${S}"
    if [ -f "$RUN/best.pt" ]; then
      echo "[skip-train] $RUN"
    else
      echo "=== train $DS seed$S (max_epochs=$EP) $(date -Iseconds) ==="
      "$PY" code/backbone/train_clean.py \
        --data "$DR" --dataset "$DS" --model TCompoundE --seed "$S" \
        --out "$RUN" --hp-profile paper \
        --max-epochs "$EP" --min-epochs "$EP" --patience 999 --valid-every 5 \
        || { echo "FAIL train $DS seed$S"; exit 3; }
      [ -f "$RUN/best.pt" ] || { echo "FAIL: no best.pt for $DS seed$S"; exit 3; }
      if [ "$KEEP_LAST" != "1" ]; then rm -f "$RUN/last.pt"; fi
    fi

    echo "=== eval $DS seed$S $(date -Iseconds) ==="
    "$PY" code/backbone/eval_test.py \
      --data "$DR" --dataset "$DS" --run "$RUN" \
      --out "$OUTDIR/${DS}_s${S}_test.json" \
      || { echo "FAIL eval $DS seed$S"; exit 3; }
    [ -f "$OUTDIR/${DS}_s${S}_test.json" ] || { echo "FAIL: no json for $DS seed$S"; exit 3; }
  done
done

echo "TCE_PAPER_DONE $(date -Iseconds)"
