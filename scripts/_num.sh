cd /root/dsr || exit 3
python3 - <<'PY'
import glob, json

print("### T2 freq")
d = json.load(open('results/local/tce_paper/freq_3seed_summary.json'))
for k, v in d.items():
    print(f"{k} base={v['base_mean']:.6f} n={v['n_seeds']}")
    for n, x in v['variants'].items():
        print(f"  {n:<22} {x['mean']:+.6f} sd {x['sd']:.6f}")

print("### T4 tie")
for p in sorted(glob.glob('results/local/tce_paper/review/tie_*.json')):
    d = json.load(open(p))
    b, f = d['backbone_mrr'], d['fused_mrr']
    print(p.split('/')[-1], 'n_q', d['n_q'],
          'bb opt/avg/pes %.6f/%.6f/%.6f' % (b['opt'], b['avg'], b['pes']),
          'fused %.6f/%.6f/%.6f' % (f['opt'], f['avg'], f['pes']))

print("### T4 zero")
for p in sorted(glob.glob('results/local/tce_paper/review/zero_*.json')):
    d = json.load(open(p))
    print(p.split('/')[-1], {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items() if k != 'per_arm'})

print("### T7 agreement")
for p in sorted(glob.glob('results/local/tce_paper/agreement/*_s*.json')):
    d = json.load(open(p))
    print(p.split('/')[-1], ' '.join('%s n=%d d=%+.5f' % (b, v['n'], v['both_minus_dr']) for b, v in d['buckets'].items()))
PY
