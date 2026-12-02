cd /root/dsr || exit 3
sed -i 's/\r$//' _tnt_arms_a2.sh
bash -n _tnt_arms_a2.sh || exit 3
tmux kill-session -t tntA2 2>/dev/null
tmux new-session -d -s tntA2 'cd /root/dsr && bash _tnt_arms_a2.sh > work/tnt_a2.log 2>&1'
sleep 20
tmux ls
tail -3 work/tnt_a2.log
echo "--- tntB tail ---"; tail -2 work/fa_tnt_B.log
df -h / | tail -1
