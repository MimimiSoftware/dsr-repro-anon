#!/usr/bin/env bash
# Wait for the user-started torch install, add the official-repo extras, then launch
# P0.5 (official TCompoundE on public GDELT) and P1 (our ICEWS14 seed0 gate).
set -uo pipefail
cd /root/dsr || exit 1
mkdir -p runs results/local/paper_hp work
log() { echo "[$(date -Iseconds)] $*"; }

log "waiting for torch (up to 40 min)"
ok=0
for i in $(seq 1 240); do
  if python3 -c 'import torch' 2>/dev/null; then ok=1; break; fi
  sleep 10
done
[ "$ok" = "1" ] || { log "AUTOSTART_FAIL: torch missing after 40 min"; exit 3; }
python3 scripts/_chk.py

log "installing official-repo extras (scikit-learn, scipy, tqdm)"
python3 -m pip install --no-cache-dir -q scikit-learn scipy tqdm 2>&1 | tail -3
python3 -c 'import sklearn, scipy, tqdm; print("extras ok", sklearn.__version__, scipy.__version__)' || { log "AUTOSTART_FAIL: extras"; exit 3; }

log "launching P0.5 official + P1 ICEWS14 seed0"
tmux kill-session -t p05off 2>/dev/null
tmux new-session -d -s p05off 'cd /root/dsr && bash scripts/_p05_official_gdelt.sh > work/p05off.log 2>&1'
sleep 10
tmux new-session -d -s p1icews 'cd /root/dsr && DS_LIST=ICEWS14 SEEDS="0" bash scripts/_tce_paper_hp.sh > work/p1_icews14_s0.log 2>&1'
sleep 5
tmux ls
log "AUTOSTART_OK"
