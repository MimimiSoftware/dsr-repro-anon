cd /root/dsr || exit 3
echo "== tmux panes =="; tmux ls 2>&1; tmux capture-pane -p -t tntB 2>/dev/null | tail -5
echo "== procs =="; pgrep -af 'five_arms|dense_knn_gpu|clean_eval|train_clean' | head -10 || echo none
echo "== logs =="; ls -l --time-style=+%H:%M work/fa_tnt*.log 2>/dev/null | awk '{print $6, $7}'
echo "--- tail A ---"; tail -3 work/fa_tnt_A.log 2>/dev/null
echo "--- tail B ---"; tail -3 work/fa_tnt_B.log 2>/dev/null
echo "== big work files =="; du -sh work/*.npz 2>/dev/null | sort -h | tail -6
