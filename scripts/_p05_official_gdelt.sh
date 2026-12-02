#!/usr/bin/env bash
# P0.5 -- implementation-equivalence check (the cheap one).
#
# Runs the *official* TCompoundE learner.py on the public GDELT split with the
# hyperparameters from its README, so that we can tell "our re-implementation is
# faithful" apart from "our hyperparameters were wrong" BEFORE spending 17 h of
# GPU on the ICEWS runs.
#
# Companion run:  DS_LIST=GDELT SEEDS="0" bash scripts/_tce_paper_hp.sh
# Pass criteria (see docs/TCompoundE文献复现标准_20261124.md):
#   * official single seed >= 0.42  (proves code + data + eval pipeline works here)
#   * |official - ours| <= 0.005    (proves our train_clean.py is equivalent)
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
OFF="${OFF:-work/tce_official}"
EPOCHS="${EPOCHS:-50}"

die() { echo "FAIL: $*"; exit 3; }

[ -d ref/tce_official ] || die "ref/tce_official missing (official repo not shipped)"
[ -f data/GDELT_public/train.pickle ] || die "data/GDELT_public/train.pickle missing"
[ -f data/GDELT_public/to_skip.pickle ] || die "data/GDELT_public/to_skip.pickle missing (official eval needs it)"

mkdir -p "$OFF/data/GDELT" work
PUB="$(cd data/GDELT_public && pwd)"
for f in train valid test to_skip; do
  ln -sfn "$PUB/${f}.pickle" "$OFF/data/GDELT/${f}.pickle"
done
ls -l "$OFF/data/GDELT" || die "symlink setup failed"

"$PY" - <<'PYCHECK' || die "python deps missing (sklearn / setuptools)"
import sklearn, pkg_resources  # noqa: F401
print("deps ok")
PYCHECK

# The official learner.py resolves DATA_PATH = "data/" relative to the CWD,
# and imports models/datasets from its own directory (sys.path[0]).
cd "$OFF" || die "cannot cd $OFF"
echo "=== official TCompoundE on public GDELT, 1 run, ${EPOCHS} epochs, $(date -Iseconds) ==="
"$PY" ../../ref/tce_official/learner.py \
  --dataset GDELT --emb_reg 0.001 --time_reg 0.001 \
  --learning_rate 0.35 --rank 6000 --batch_size 2000 \
  --max_epochs "$EPOCHS" 2>&1 | tee ../official_gdelt.log
rc=${PIPESTATUS[0]}
echo "official exit=$rc"
[ "$rc" -eq 0 ] || die "official learner failed"

# Collect the final TEST line out of the official run dir.
RES="$(find results -name result.txt -print -quit)"
[ -n "$RES" ] || die "no result.txt produced"
echo "--- result.txt tail ---"
tail -4 "$RES"
echo "OFFICIAL_GDELT_DONE $(date -Iseconds)"
