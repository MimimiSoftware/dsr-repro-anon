#!/usr/bin/env bash
# Wait for the GDELT arm (tmux tntB) to finish, then run the ICEWS TNT five-arm runs
# that were killed by a CUDA OOM while both chains were competing for the GPU.
set -u
cd /root/dsr || exit 3
echo "=== watcher start $(date -Iseconds) ==="
for i in $(seq 1 240); do
  if ! tmux has-session -t tntB 2>/dev/null; then
    echo "[ok] tntB gone at $(date -Iseconds)"
    break
  fi
  sleep 60
done
sleep 20
echo "=== tntA2 ICEWS14 s2 $(date -Iseconds) ==="
VARIANTS="TNT_ICEWS14" SEEDS="2" bash scripts/_remote_five_arms.sh > work/fa_tnt_A2_s2.log 2>&1 || echo "[warn] ICEWS14 s2"
rm -f work/*_scan.base.npz; df -h / | tail -1

echo "=== tntA2 ICEWS05-15 all seeds $(date -Iseconds) ==="
VARIANTS="TNT_ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh > work/fa_tnt_A2_0515.log 2>&1 || echo "[warn] ICEWS05-15"
rm -f work/*_scan.base.npz; df -h / | tail -1
echo TNT_ARMS_DONE $(date -Iseconds)
