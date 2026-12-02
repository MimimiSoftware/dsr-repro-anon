#!/bin/bash
# Wait for seed2 training to finish, then evaluate it.
# Needed because the original chain (tmux pubtce12) loaded an older copy of
# scripts/_pub_tce.sh; that file has since been rewritten, so bash re-reads
# shifted offsets and dies with "syntax error near unexpected token `fi'"
# instead of running the evaluation. This watcher does the evaluation itself.
set -uo pipefail
cd /root/dsr || exit 1
RUN=runs/tcompounde_GDELT_public_seed2
echo "=== watcher start $(date -Is) waiting for $RUN/training_done.json"

waited=0
while [ ! -f "$RUN/training_done.json" ]; do
  # match only real trainer processes (exclude this watcher's own grep)
  if ! ps -eo args | grep "train_clean[.]py" | grep -qv grep; then
    echo "!! trainer gone with no training_done.json at ${waited}s $(date -Is)"
    sleep 180
    [ -f "$RUN/training_done.json" ] || { echo "!! giving up (seed2 incomplete)"; exit 4; }
  fi
  sleep 60; waited=$((waited+60))
  if [ "$waited" -gt 21600 ]; then echo "!! watcher timeout"; exit 5; fi
done

echo "=== seed2 training done $(date -Is)"
cat "$RUN/training_done.json"; echo
# the original chain must not also start an evaluation on the same cache files
tmux kill-session -t pubtce12 2>/dev/null && echo "=== killed pubtce12"
sleep 30

echo "=== seed2 eval start $(date -Is)"
SEEDS=2 bash scripts/_pub_tce.sh > work/pub_tce_s2_eval.log 2>&1
rc=$?
echo "=== seed2 eval exit=$rc $(date -Is)"
tail -20 work/pub_tce_s2_eval.log
exit $rc
