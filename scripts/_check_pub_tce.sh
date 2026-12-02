#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
# the bundle already ships pubdata/GDELT/*; drop the stray self-referential symlink the ln created
[ -L pubdata/GDELT/GDELT_public ] && rm -f pubdata/GDELT/GDELT_public
ls -l pubdata/GDELT | head
echo "--- required files"
for f in train.pickle valid.pickle test.pickle validation_filter.pickle test_filter.pickle metadata_clean.json; do
  [ -f "pubdata/GDELT/$f" ] && echo "ok  $f" || echo "MISSING $f"
done
echo "--- pip"
tail -3 work/pip.log
tmux ls 2>&1
df -h / | tail -1