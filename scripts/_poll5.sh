#!/bin/bash
cd /root/dsr || exit 1
for S in 0 1; do
  python3 - <<PY
import torch, json
d = torch.load("runs/tcompounde_GDELT_public_seed$S/last.pt", map_location="cpu", weights_only=False)
print("s$S epoch=%d best=%.6f anchor=%.6f bad=%d remaining_validations=%d" % (
    d["epoch"], d["best"], d["anchor"], d["bad"], max(0, 10 - d["bad"])))
PY
done
echo "=== curve tail"
tail -2 runs/tcompounde_GDELT_public_seed0/curve.jsonl
echo "=== tmux"; tmux ls 2>&1
echo "=== out"; ls results/local/pub_tce 2>/dev/null | head