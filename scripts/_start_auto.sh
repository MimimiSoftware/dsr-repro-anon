#!/usr/bin/env bash
cd /root/dsr || exit 1
tmux kill-session -t auto 2>/dev/null
tmux new-session -d -s auto 'bash /root/dsr/scripts/_autostart.sh > /root/dsr/work/autostart.log 2>&1'
sleep 3
echo "--- tmux ---"
tmux ls
echo "--- autostart.log ---"
tail -5 work/autostart.log 2>/dev/null
echo START_AUTO_OK
