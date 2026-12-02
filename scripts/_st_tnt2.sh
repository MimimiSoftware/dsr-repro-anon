cd /root/dsr || exit 3
echo "== time =="; date -Iseconds
echo "== tmux =="; tmux ls 2>&1
echo "== procs =="; pgrep -af 'five_arms|dense_knn_gpu|clean_eval|knn_only' | head -6 || echo none
echo "== disk =="; df -h / | tail -1
echo "== tnt_a2.log tail =="; tail -12 work/tnt_a2.log
echo "== 0515 log tail =="; tail -6 work/fa_tnt_A2_0515.log 2>/dev/null
echo "== DONE markers =="; grep -h 'TNT_ARMS_DONE\|FIVE_ARMS_DONE' work/tnt_a2.log work/fa_tnt_A2_*.log 2>/dev/null | tail -4
echo "== TNT json =="; ls -1 results/local/tce_paper/ | grep -c TNT
ls -1 results/local/tce_paper/ | grep TNT | sed 's/_test.*//' | sort -u
