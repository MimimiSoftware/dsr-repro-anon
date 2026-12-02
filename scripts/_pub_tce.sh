#!/bin/bash
# Public-split GDELT x TCompoundE: train 1-3 seeds, then five-arm evaluation at full scale.
#
# Layout expected on the box (see docs/公开划分TCompoundE_上机手册.md):
#   $ROOT/code/{backbone,knn}      <- from dsr_repro
#   $ROOT/data/GDELT_public/{train,valid,test}.pickle, validation_filter.pickle,
#                             test_filter.pickle, metadata_clean.json
#   $ROOT/pubdata/GDELT -> ../data/GDELT_public   (train_clean.py wants <root>/<DATASET>)
#
# Usage:  SEEDS="0" bash _pub_tce.sh            # one seed first (recommended)
#         SEEDS="0 1 2" bash _pub_tce.sh        # all three
# Env knobs: QSTRIDE (default 1, full 683,922 directions), CONFIGS, CP_G1, DR_G2,
#            SKIP_TRAIN=1 (reuse existing best.pt), KEEP_CACHE=1 (do not delete nb caches)
#
# Every stage is checked: a failing stage stops the script with a non-zero exit
# instead of letting the chain print PUB_TCE_DONE on empty results.
set -uo pipefail

ROOT="${ROOT:-/root/dsr}"
cd "$ROOT" || exit 1
SEEDS="${SEEDS:-0}"
QSTRIDE="${QSTRIDE:-1}"
CONFIGS="${CONFIGS:-128:0.1,256:0.1,512:0.1}"
CP_G1="${CP_G1:-0,0.002,0.005,0.02,0.1,0.5,2,5}"
DR_G2="${DR_G2:-0,0.1,0.2,0.3,1,3,10,40}"
K="${K:-512}"
OUT="results/local/pub_tce"
mkdir -p "$OUT" work runs logs
# code/knn reads splits from <root>/data/<DATASET>; the bundle ships them under pubdata/GDELT.
# Without this link every code/knn stage dies with FileNotFoundError: data/GDELT_public/train.pickle
# (that is what happened to the first seed0/seed1 eval attempts on 2026-11-21).
mkdir -p data
[ -e data/GDELT_public ] || ln -s ../pubdata/GDELT data/GDELT_public

die() { echo "!! $* $(date -Is)"; exit 3; }

echo "=== PUB_TCE start $(date -Is) seeds=[$SEEDS] q_stride=$QSTRIDE k=$K ==="
python - <<'PY' || die "data check failed"
import json, pickle
from pathlib import Path
d = Path("data/GDELT_public")
need = ["train.pickle","valid.pickle","test.pickle","validation_filter.pickle",
        "test_filter.pickle","metadata_clean.json"]
missing = [f for f in need if not (d/f).exists()]
assert not missing, f"missing in data/GDELT_public: {missing}"
meta = json.loads((d/"metadata_clean.json").read_text())
print("[data] sizes=%s counts=%s" % (meta["sizes"], meta["counts"]), flush=True)
for s in ("train","valid","test"):
    with (d/f"{s}.pickle").open("rb") as f:
        a = pickle.load(f)
    print(f"[data] {s}: {a.shape}", flush=True)
PY

for S in $SEEDS; do
  RUN="runs/tcompounde_GDELT_public_seed${S}"
  if [ ! -f "$RUN/best.pt" ] && [ "${SKIP_TRAIN:-0}" != "1" ]; then
    echo "=== train seed $S $(date -Is) ==="
    ( cd code/backbone && python train_clean.py \
        --data ../../pubdata --dataset GDELT --model TCompoundE \
        --seed "$S" --out "../../$RUN" \
        --max-epochs 400 --min-epochs 100 --patience 10 --valid-every 5 ) \
      2>&1 | tee -a "work/pub_tce_train_s${S}.log"
    echo "=== train seed $S done $(date -Is) ==="
  else
    echo "=== train seed $S skipped (best.pt present or SKIP_TRAIN=1) ==="
  fi
  [ -f "$RUN/best.pt" ] || die "seed $S has no best.pt"
  python -c "import json;c=json.load(open('$RUN/config.json'));print('[cfg] seed $S hp=%s sizes=%s'%(c['hp'],c['sizes']))" || die "config read failed"

  for SP in valid test; do
    NB="work/pub_tce_s${S}_${SP}_nb.npz"
    echo "=== cache seed $S $SP $(date -Is) ==="
    python code/knn/dense_knn_gpu.py --data data/GDELT_public --runtime code/backbone \
      --run "$RUN" --split "$SP" --k "$K" --q_stride "$QSTRIDE" \
      --store-chunk 20000 --q-chunk 4096 --stop_after_cache \
      --cache "$NB" --out "work/pub_tce_s${S}_${SP}_scan.json" \
      2>&1 | tee -a "work/pub_tce_scan_s${S}.log"
    [ -f "$NB" ] || die "scan failed for seed $S $SP (no $NB)"

    if [ "$SP" = "valid" ]; then
      echo "=== select seed $S on VALID $(date -Is) ==="
      python code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
        --run "$RUN" --backbone TCompoundE --rank 2000 --split valid --nb "$NB" \
        --q_stride "$QSTRIDE" --configs "$CONFIGS" --cp_g1 "$CP_G1" --dr_g2 "$DR_G2" \
        --label "GDELT_public/TCompoundE_s${S}" --out "$OUT/s${S}_valid.json" \
        2>&1 | tee -a "work/pub_tce_eval_s${S}.log"
      [ -f "$OUT/s${S}_valid.json" ] || die "VALID selection failed for seed $S"
    else
      echo "=== TEST seed $S $(date -Is) ==="
      python code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
        --run "$RUN" --backbone TCompoundE --rank 2000 --split test --nb "$NB" \
        --q_stride "$QSTRIDE" --picks "$OUT/s${S}_valid.json" --dump_ranks \
        --label "GDELT_public/TCompoundE_s${S}" --out "$OUT/s${S}_test.json" \
        2>&1 | tee -a "work/pub_tce_eval_s${S}.log"
      [ -f "$OUT/s${S}_test.json" ] || die "TEST eval failed for seed $S"
      python code/knn/clean_eval.py --data data/GDELT_public --runtime code/backbone \
        --run "$RUN" --backbone TCompoundE --rank 2000 --split test --nb "$NB" \
        --q_stride "$QSTRIDE" --picks "$OUT/s${S}_valid.json" --shuffle_values \
        --label "GDELT_public/TCompoundE_s${S}_shuffled" --out "$OUT/s${S}_test_shuffled.json" \
        2>&1 | tee -a "work/pub_tce_eval_s${S}.log"
      [ -f "$OUT/s${S}_test_shuffled.json" ] || die "shuffled control failed for seed $S"
      python code/knn/knn_only.py --data data/GDELT_public --split test --nb "$NB" \
        --q_stride "$QSTRIDE" --configs "$CONFIGS" \
        --out "$OUT/s${S}_test_pure.json" 2>&1 | tee -a "work/pub_tce_eval_s${S}.log"
      [ -f "$OUT/s${S}_test_pure.json" ] || die "pure retrieval failed for seed $S"
    fi
    if [ "${KEEP_CACHE:-0}" != "1" ]; then rm -f "$NB"; fi
    df -h "$ROOT" | tail -1
  done
  echo "=== seed $S finished $(date -Is) ==="
  ls -l "$OUT" | tail -6
done

echo "PUB_TCE_DONE $(date -Is)"
