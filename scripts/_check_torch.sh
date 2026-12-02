#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
echo "--- pip tail"
tail -4 work/pip.log
echo "--- torch check"
python3 -c "import torch,numpy;print('torch',torch.__version__,'cuda',torch.version.cuda,'avail',torch.cuda.is_available(),'npm',numpy.__version__,'gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NA')" 2>&1 | tail -3
echo "--- tmux"
tmux ls 2>&1
df -h / | tail -1