#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
tar xzf pub_tce_bundle.tar.gz
ln -sfn ../data/GDELT_public pubdata/GDELT
echo "--- tree"
ls -1 pubdata/GDELT | head
python3 -c "import json;m=json.load(open('pubdata/GDELT/metadata_clean.json'));print('sizes',m['sizes'],'counts',m['counts'])"
echo "--- syntax"
bash -n scripts/_pub_tce.sh && echo SYNTAX_OK
echo "--- pip progress"
tail -2 work/pip.log
df -h / | tail -1