cd /root/dsr || exit 3
echo "== time =="; date -Iseconds
echo "== gpu =="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "== tmux =="; tmux ls 2>&1
echo "== disk =="; df -h / | tail -1
echo "== tnt backbones =="; ls -1 runs/tntcomplex_*/best.pt 2>/dev/null
echo "== kept caches =="; ls -l work/fa_TNT_*_nb.npz 2>/dev/null | awk '{print $5, $9}'
echo "== existing tnt results =="; ls -1 results/local/tce_paper/ | grep -i tnt || echo none
echo "== five-arm script TNT variants =="; grep -nE 'TNT_ICEWS14\)|TNT_ICEWS05-15\)|TNT_GDELT_PUB\)|TNT_GDELT_DCLEAN\)' scripts/_remote_five_arms.sh
