#!/usr/bin/env bash
# A-group driver on i-1.gpushare.com:
#   step 1  TNTComplEx five arms (two chains in parallel)
#   step 2  case (b) note: iso / tie-form / freq below are added by later scripts
set -u
cd /root/dsr || exit 3
pkill -f _remote_five_arms.sh 2>/dev/null
tmux kill-session -t tntA 2>/dev/null; tmux kill-session -t tntB 2>/dev/null
tmux new-session -d -s tntA 'cd /root/dsr && VARIANTS="TNT_ICEWS14 TNT_ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh > work/fa_tnt_A.log 2>&1'
sleep 5
tmux new-session -d -s tntB 'cd /root/dsr && VARIANTS="TNT_GDELT_DCLEAN TNT_GDELT_PUB" SEEDS="0" bash scripts/_remote_five_arms.sh > work/fa_tnt_B.log 2>&1'
sleep 45
tmux ls
echo "--- A"; tail -3 work/fa_tnt_A.log
echo "--- B"; tail -3 work/fa_tnt_B.log
echo A1_LAUNCHED $(date -Iseconds)
