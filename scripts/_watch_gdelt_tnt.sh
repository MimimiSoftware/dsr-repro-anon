#!/usr/bin/env bash
# GDELT TNTComplEx backbone: only seed 0 is affordable (one epoch costs 4.5-9.4 min).
# Wait for the D-clean seed-0 TEST json, then stop the 3-seed chain and run the
# public split seed 0 only, so the chain never spends hours on seeds 1 and 2.
cd /root/dsr || exit 3
J=results/local/paper_tnt/GDELT_DCLEAN_s0_test.json
for i in $(seq 1 720); do
  [ -f "$J" ] && break
  sleep 60
done
if [ ! -f "$J" ]; then echo "WATCH_GDELT_FAIL no json after 12h"; exit 4; fi
echo "=== dclean s0 done $(date -Iseconds) ; stopping the 3-seed chain ==="
tmux kill-session -t CG 2>/dev/null
sleep 3
tmux new-session -d -s CG2 'cd /root/dsr && LIST="GDELT_PUB" SEEDS="0" bash scripts/_tnt_hp.sh > work/tnt_CG2.log 2>&1'
echo "=== started CG2 (GDELT_PUB seed0) $(date -Iseconds) ==="
echo WATCH_GDELT_OK
