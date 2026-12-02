cd /root/dsr || exit 3
echo "== fix2 stage =="; grep -E '^== |TAU3V2_DONE|TIMING_STREAM_DONE|FIX2_DONE|FAIL' work/fix2.log | tail -8
echo "== tau3 v2 =="
python3 - <<'PY'
import json, os
JOINT = {'ICEWS14': (256, 0.05), 'ICEWS05-15': (512, 0.05), 'GDELT': (512, 0.05)}
for v in JOINT:
    p2 = f'results/local/tce_paper/tau3/{v}_TCompoundE_taucp3_test_v2.json'
    p0 = f'results/local/tce_paper/tau3/{v}_TCompoundE_taucp30_test.json'
    if not (os.path.exists(p2) and os.path.exists(p0)):
        print(v, 'pending'); continue
    d0, d2 = json.load(open(p0)), json.load(open(p2))
    a0 = max(a['all'] for a in d0['arms']['both'])
    b = max(d2['arms']['both'], key=lambda a: a['all'])
    print('%-11s tau30 %.6f | tau3v2 %.6f | delta %+.6f | picked k=%s g1=%s g2=%s' % (
        v, a0, b['all'], b['all'] - a0, b['k'], b['g1'], b['g2']))
PY
df -h / | tail -1; tmux ls 2>&1
