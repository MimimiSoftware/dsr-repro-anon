cd /root/dsr || exit 3
python3 - <<'PY'
import glob, json, os, re, statistics as st

TCE = {  # already published (paper-HP TCompoundE)
    'ICEWS14': [0.000670, 0.000526, 0.000726],
    'ICEWS05-15': [0.004665, 0.004240, 0.004567],
    'GDELT_PUB': [0.007162, 0.008600, 0.008476],
    'GDELT_DCLEAN': [0.014294, 0.010145, 0.014253],
}

res = {}
for p in sorted(glob.glob('results/local/tce_paper/iso_TNT_*.json')):
    tag = re.sub(r'^iso_', '', p.split('/')[-1])[:-5]         # TNT_ICEWS14_s0
    v, s = tag.rsplit('_s', 1)
    joint_p = 'results/local/tce_paper/%s_s%s_test.json' % (v, s)
    if not os.path.exists(joint_p):
        print('[skip] no joint for', tag); continue
    joint = max(a['all'] for a in json.load(open(joint_p))['arms']['both'])
    cpoff = max(a['all'] for a in json.load(open(p))['arms']['both'])
    res.setdefault(v, []).append(joint - cpoff)
    print('%-22s joint %.6f  CP-off %.6f  delta3 %+0.6f' % (tag, joint, cpoff, joint - cpoff))

print()
for v, ds in res.items():
    if len(ds) > 1:
        print('%-20s delta3 mean %+0.6f +- %.6f  (n=%d)' % (v, st.mean(ds), st.stdev(ds), len(ds)))
    else:
        print('%-20s delta3 %+0.6f  (n=1)' % (v, ds[0]))
print()
print('reference — TCompoundE (paper-HP) delta3:')
for k, ds in TCE.items():
    print('  %-14s %+0.6f' % (k, st.mean(ds)))
PY
