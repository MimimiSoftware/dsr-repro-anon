#!/bin/bash
set -uo pipefail
nvidia-smi | head -4
echo "--- python"
python3 -V
python3 -c 'import numpy;print("numpy",numpy.__version__)' 2>&1 | tail -1
echo "--- disk"
df -h / | tail -1
mkdir -p /root/dsr/work
cd /root/dsr || exit 1
tmux kill-server 2>/dev/null
tmux new-session -d -s pip "pip3 install --no-cache-dir 'torch==2.4.0' 'numpy==1.26.4' --index-url https://download.pytorch.org/whl/cu121 > /root/dsr/work/pip.log 2>&1"
sleep 10
tmux ls
tail -3 /root/dsr/work/pip.log 2>/dev/null