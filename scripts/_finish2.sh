#!/usr/bin/env bash
# Retry the three steps that failed: timing (05-15, GDELT), tau3 (GDELT), agreement (all).
set -u
cd /root/dsr || exit 3
PY=python3
OUT=results/local/tce_paper
mkdir -p "$OUT/timing" "$OUT/tau3" "$OUT/agreement" work

echo "=== [A] task6 timing 05-15 + GDELT $(date -Iseconds) ==="
bash _task6_one.sh "ICEWS05-15 GDELT" > work/task6b.log 2>&1 || echo "[warn] timing"
rm -f work/*.base.npz; df -h / | tail -1

echo "=== [B] task5 tau3 GDELT $(date -Iseconds) ==="
bash _task5_part.sh GDELT > work/task5_gdelt.log 2>&1 || echo "[warn] tau3 GDELT"
rm -f work/tau3_*_nb.npz work/*.base.npz; df -h / | tail -1

echo "=== [C] task7 agreement all $(date -Iseconds) ==="
bash _task7_agreement.sh "ICEWS14 ICEWS05-15 GDELT_DCLEAN" "0 1 2" > work/task7.log 2>&1 || echo "[warn] agreement"
rm -f work/*.base.npz; df -h / | tail -1
echo FINISH2_DONE $(date -Iseconds)
