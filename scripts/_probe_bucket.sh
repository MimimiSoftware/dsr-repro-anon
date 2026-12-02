cd /root/dsr || exit 3
python3 - <<'PY'
import os, pickle, sys
import numpy as np
sys.path.insert(0, 'code/knn')
from cache_scores import build_history, raw_prior
import tkg_knn as T

EXPECT = {'ICEWS14': (374, 3754, 13798), 'ICEWS05-15': (574, 7522, 84088)}

def rd(ds, sp):
    with open(f'data/{ds}/{sp}.pickle', 'rb') as f:
        return np.asarray(pickle.load(f))

for ds, exp in EXPECT.items():
    tr, va, te = rd(ds, 'train'), rd(ds, 'valid'), rd(ds, 'test')
    n_ent, n_rel, _ = T.infer_sizes(tr)
    q = T.make_queries(te, n_rel)
    for name, hist_src in (('train', tr), ('train+valid', np.concatenate([tr, va]))):
        hist = build_history(hist_src)
        pri = raw_prior(q[:, 0].astype(np.int64), q[:, 1].astype(np.int64),
                        q[:, 3].astype(np.int64), hist, n_rel, n_ent, 30.0, 64.0)
        nh = (pri > 0).sum(axis=1)
        b = (int((nh == 0).sum()), int(((nh >= 1) & (nh <= 9)).sum()), int((nh >= 10).sum()))
        print(f'{ds:11s} hist={name:11s} buckets={b} expected={exp} match={b == exp}')
PY
