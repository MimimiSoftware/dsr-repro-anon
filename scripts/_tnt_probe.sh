#!/usr/bin/env bash
# Capacity / learning-rate probe for the TNTComplEx implementation (ICEWS14).
#   RANK=2000 LR=0.1 EPOCHS=100 TAG=r2000_lr01 bash scripts/_tnt_probe.sh
# Trains one configuration, evaluates TEST, prints one summary line.
set -u
cd /root/dsr || exit 3
PY="${PY:-python3}"
RANK="${RANK:-500}"
LR="${LR:-0.1}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-1000}"
EMB="${EMB:-0.01}"
TIME="${TIME:-0.01}"
TAG="${TAG:-r${RANK}_lr${LR}}"
OUT=results/local/tnt_probe
mkdir -p "$OUT" work

die() { echo "FAIL[$TAG]: $*"; exit 3; }

echo "=== probe $TAG rank=$RANK lr=$LR batch=$BATCH emb=$EMB time=$TIME epochs=$EPOCHS $(date -Iseconds) ==="
"$PY" code/backbone/train_clean.py \
  --data data --dataset ICEWS14 --model TNTComplEx --seed 0 \
  --out "runs/tnt_probe_${TAG}" --rank "$RANK" \
  --max-epochs "$EPOCHS" --min-epochs "$EPOCHS" --patience 999 --valid-every 10 \
  > "work/probe_${TAG}.log" 2>&1 || die "train"
[ -f "runs/tnt_probe_${TAG}/best.pt" ] || die "no best.pt"

"$PY" code/backbone/eval_test.py \
  --data data --dataset ICEWS14 --run "runs/tnt_probe_${TAG}" --split test \
  --out "$OUT/${TAG}_test.json" > "work/probe_eval_${TAG}.log" 2>&1 || die "eval"

"$PY" - "$OUT" "$TAG" "$RANK" "$LR" <<'PY'
import json, sys
from pathlib import Path
out, tag, rank, lr = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.loads((Path(out) / f"{tag}_test.json").read_text())
f = d["filters"]["test_filter"]
print(f"PROBE {tag} rank={rank} lr={lr} TEST mrr={f['mrr']:.6f} "
      f"h1={f['h1']:.4f} h3={f['h3']:.4f} h10={f['h10']:.4f}")
PY
echo "PROBE_DONE $TAG $(date -Iseconds)"
