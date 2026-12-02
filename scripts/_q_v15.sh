cd /root/dsr || exit 3
echo "== time =="; date +%H:%M:%S
echo "== pkg =="; ls -l work/tntpkg/*.tar.gz 2>/dev/null | awk '{print $5, $9}'
echo "== log =="; grep -E '^\[pkg\]|^=== up|state=|TNT_UPLOAD_ALL_DONE|warn' work/upload_v15.log | tail -14
echo "== disk =="; df -h / | tail -1
