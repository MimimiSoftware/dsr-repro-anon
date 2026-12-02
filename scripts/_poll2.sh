#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
echo "=== seed0 valid points"; grep -o '"epoch": [0-9]*, .*"valid": {[^}]*}' work/pub_tce_s0.log | tail -4
echo "=== seed0 best"; cat runs/tcompounde_GDELT_public_seed0/best.json 2>/dev/null
echo "=== seed1 valid points"; grep -o '"epoch": [0-9]*, .*"valid": {[^}]*}' work/pub_tce_s12.log | tail -3
echo "=== epochs done"; echo "s0: $(wc -l < runs/tcompounde_GDELT_public_seed0/curve.jsonl)"; echo "s1: $(wc -l < runs/tcompounde_GDELT_public_seed1/curve.jsonl 2>/dev/null || echo 0)"
echo "=== rss"; ps -o etime=,pcpu=,rss= -p $(pgrep -f train_clean.py | tr '\n' ',' | sed 's/,$//') 2>/dev/null
df -h / | tail -1