#!/bin/bash
cd /root/dsr || exit 1
echo "=== tmux"; tmux ls 2>&1
echo "=== procs"; ps -eo pid,etimes,args | grep -E "clean_eval|dense_knn_gpu" | grep -v grep | head
echo "=== s0 eval2 tail"; tail -4 work/pub_tce_s0_eval2.log 2>/dev/null
echo "=== s1 eval2 tail"; tail -4 work/pub_tce_s1_eval2.log 2>/dev/null
echo "=== work npz"; ls -l work/*.npz 2>/dev/null
echo "=== gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader