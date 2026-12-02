cd /root/dsr || exit 3
# everything a third party needs to *recompute* the TNT tables without a GPU:
# per-query filtered rank dumps (H@k / buckets / bootstrap) and run metadata.
tar czf /root/dsr/tnt_repro.tar.gz \
  results/local/tce_paper/TNT_*_test_ranks.npz \
  $(find runs/tntcomplex_* -maxdepth 1 -type f ! -name 'best.pt' ! -name 'last.pt' | sort) \
  results/local/tnt_probe \
  work/tnt_ICEWS14_fid_seed0.log work/tnt_probe_r500_lr01.log \
  work/tnt_probe_r2000_lr01.log work/tnt_probe_r8000_lr01.log 2>/dev/null
ls -l /root/dsr/tnt_repro.tar.gz | awk '{print $5}'
tar tzf /root/dsr/tnt_repro.tar.gz | head -8
