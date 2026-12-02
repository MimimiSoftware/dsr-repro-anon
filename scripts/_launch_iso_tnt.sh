cd /root/dsr || exit 3
tmux kill-session -t isot 2>/dev/null
tmux new-session -d -s isot 'cd /root/dsr && \
  bash _iso_test_tnt.sh TNT_ICEWS14 "0 1 2" > work/iso_tnt_icews14.log 2>&1; \
  rm -f work/*.base.npz; \
  bash _iso_test_tnt.sh TNT_ICEWS05-15 "0 1 2" > work/iso_tnt_0515.log 2>&1; \
  rm -f work/*.base.npz; \
  bash _iso_test_tnt.sh TNT_GDELT_DCLEAN "0" > work/iso_tnt_gdc.log 2>&1; \
  rm -f work/*.base.npz; \
  bash _iso_test_tnt.sh TNT_GDELT_PUB "0" > work/iso_tnt_gpub.log 2>&1; \
  rm -f work/*.base.npz; \
  echo ISO_TNT_ALL_DONE $(date -Iseconds) > work/iso_tnt_done.txt'
sleep 25
tmux ls; tail -4 work/iso_tnt_icews14.log 2>/dev/null
