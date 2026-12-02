#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
mkdir -p data
if [ ! -e data/GDELT_public ]; then
  ln -s ../pubdata/GDELT data/GDELT_public
fi
ls -l data/ data/GDELT_public/ | head -12
echo "=== readable check"
python3 -c "
import pickle,json
from pathlib import Path
d=Path('data/GDELT_public')
for f in ['train','valid','test']:
    with (d/(f+'.pickle')).open('rb') as fh: a=pickle.load(fh)
    print(f, a.shape)
print('meta', json.loads((d/'metadata_clean.json').read_text())['counts'])
print('filters', (d/'validation_filter.pickle').exists(), (d/'test_filter.pickle').exists())
"
# make the fix permanent for future runs
if ! grep -q 'data/GDELT_public' scripts/_pub_tce.sh; then echo "!! script missing expected path (unexpected)"; fi
grep -q 'ln -s ../pubdata/GDELT data/GDELT_public' scripts/_pub_tce.sh || sed -i '18a mkdir -p data; [ -e data/GDELT_public ] || ln -s ../pubdata/GDELT data/GDELT_public' scripts/_pub_tce.sh
sed -n '16,22p' scripts/_pub_tce.sh