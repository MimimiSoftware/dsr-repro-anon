#!/bin/bash
cd /root/dsr || exit 1
echo "--- tmux"; tmux ls 2>&1
echo "--- log tail"; tail -3 work/p1.log 2>/dev/null
echo "--- gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
for D in runs/tcompounde_ICEWS14_r4000_seed0 runs/tcompounde_ICEWS05-15_r4000_seed0; do
  echo "== ${D}"
  if [ -f "${D}/best.json" ]; then cat "${D}/best.json"; echo; fi
  if [ -f "${D}/curve.jsonl" ]; then tail -1 "${D}/curve.jsonl"; fi
  if [ -f "${D}/training_done.json" ]; then cat "${D}/training_done.json"; echo; fi
done
