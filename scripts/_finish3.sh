#!/usr/bin/env bash
# Remaining work: GDELT agreement (nb must match the dump, i.e. q_stride 1) and the
# two timing rows that were OOM-killed / not yet run.
set -u
cd /root/dsr || exit 3
rm -f work/*.base.npz; df -h / | tail -1

echo "=== [1] timing ICEWS05-15 $(date -Iseconds) ==="
bash _task6_one.sh "ICEWS05-15" > work/task6_0515.log 2>&1 || echo "[warn] timing 05-15"
rm -f work/*.base.npz; df -h / | tail -1

echo "=== [2] timing GDELT $(date -Iseconds) ==="
bash _task6_one.sh "GDELT" > work/task6_gdelt.log 2>&1 || echo "[warn] timing GDELT"
rm -f work/*.base.npz; df -h / | tail -1

echo "=== [3] agreement GDELT $(date -Iseconds) ==="
bash _task7_agreement.sh "GDELT_DCLEAN" "0 1 2" > work/task7_gdelt.log 2>&1 || echo "[warn] agreement GDELT"
rm -f work/*.base.npz; df -h / | tail -1
echo FINISH3_DONE $(date -Iseconds)
