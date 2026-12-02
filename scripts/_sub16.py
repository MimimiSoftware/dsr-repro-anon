import json
import numpy as np

ROOT = "/root/dsr/results/local/tce_paper/"
STRIDE = 16


def mrr(r):
    return float(np.mean(1.0 / r))


def hk(r, k):
    return float(np.mean(r <= k))


def sub(r, stride):
    half = r.shape[0] // 2
    idx = np.concatenate([np.arange(0, half, stride), half + np.arange(0, half, stride)])
    return r[idx]


print("GDELT_DCLEAN / TCompoundE(paper hp), full vs stride-16 subsample")
print("%-4s %-9s %-9s %-9s %-9s %-9s %-10s" % ("seed", "base", "CP", "DR", "DSR", "pure", "DSR-best"))
rows = []
for s in (0, 1, 2):
    z = np.load(ROOT + "GDELT_DCLEAN_s%d_test_ranks.npz" % s)
    arms = [k for k in z.files if k.startswith("rank::")]
    cpk = [k for k in arms if k.startswith("rank::cp")][0]
    drk = [k for k in arms if k.startswith("rank::dr")][0]
    bok = [k for k in arms if k.startswith("rank::both")][0]
    puk = [k for k in arms if k.startswith("rank::pure")][0]
    base_s = sub(z["base"], STRIDE)
    cp_s = sub(z[cpk], STRIDE)
    dr_s = sub(z[drk], STRIDE)
    both_s = sub(z[bok], STRIDE)
    pure_s = sub(z[puk], STRIDE)
    best = max(mrr(cp_s), mrr(dr_s), mrr(pure_s), mrr(base_s))
    d = mrr(both_s) - best
    rows.append((s, mrr(base_s), mrr(cp_s), mrr(dr_s), mrr(both_s), mrr(pure_s), d,
                 hk(both_s, 1), hk(both_s, 3), hk(both_s, 10)))
    print("%-4d %-9.6f %-9.6f %-9.6f %-9.6f %-9.6f %+10.6f" %
          (s, mrr(base_s), mrr(cp_s), mrr(dr_s), mrr(both_s), mrr(pure_s), d))

import statistics as st
def mean(i):
    return st.mean([r[i] for r in rows])
print("MEAN base %.6f cp %.6f dr %.6f both %.6f pure %.6f delta %+0.6f" %
      (mean(1), mean(2), mean(3), mean(4), mean(5), mean(6)))
print("DSR H@1/H@3/H@10 (sub16): %.4f / %.4f / %.4f" % (mean(7), mean(8), mean(9)))
print("n_directions sub16 =", sub(np.arange(504718), STRIDE).shape[0])
