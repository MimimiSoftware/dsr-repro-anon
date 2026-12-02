cd /root/dsr || exit 3
# intermediates: per-split .base.npz copies and caches whose consumers already ran
rm -f work/*_scan.base.npz
rm -f work/rv_ICEWS05-15_test_nb.npz
rm -f work/rv_ICEWS14_test_nb.npz
find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
df -h / | tail -1
du -sh work 2>/dev/null
