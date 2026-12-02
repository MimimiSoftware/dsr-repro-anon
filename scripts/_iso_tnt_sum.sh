cd /root/dsr || exit 3
python3 - <<'PY'
import glob, json, statistics as st
rows = {}
for p in sorted(glob.glob('results/local/tce_paper/iso_TNT_*.json')):
    d = json.load(open(p))
    tag = p.split('/')[-1][4:-5]
    v = tag.rsplit('_s', 1)[0]
    both = max(a['all'] for a in d['arms']['both'])
    rows.setdefault(v, []).append(both)
    print('%-24s joint %.6f' % (tag, both))
PY
