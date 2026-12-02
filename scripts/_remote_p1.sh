#!/bin/bash
# P1 stage 1: retrain TCompoundE at rank 4000 (reviewer item 04: second backbone too weak).
# Only the rank changes; every other hyper-parameter stays at the repo's TCompoundE preset
# (lr .1, batch 1000, emb .005, time .005, freq 0) so the comparison stays one-variable.
set -u
cd /root/dsr || exit 1
export PYTHONUNBUFFERED=1

for DS in ICEWS14 ICEWS05-15; do
  OUT="runs/tcompounde_${DS}_r4000_seed0"
  echo "=== TRAIN ${DS} rank4000 $(date -Is) ==="
  python3 code/backbone/train_clean.py \
    --data "data" --dataset "${DS}" --model TCompoundE --seed 0 \
    --rank 4000 --out "${OUT}" 2>&1 | tail -40
  echo "=== EXIT=$? ${OUT} ==="
  python3 - <<PY
import json, pathlib
p = pathlib.Path("${OUT}")
c = p / "config.json"
if c.exists():
    cfg = json.loads(c.read_text(encoding="utf-8"))
    print("hp", cfg.get("hp"))
d = p / "training_done.json"
if d.exists():
    print(json.dumps(json.loads(d.read_text(encoding="utf-8")), ensure_ascii=False))
PY
done
echo "P1_STAGE1_DONE $(date -Is)"
