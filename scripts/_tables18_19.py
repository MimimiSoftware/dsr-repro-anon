"""Task 1 of the supplementary plan (pure CPU, no GPU).

Table 18 (seen / unseen) and Table 19 upper panel (CP coverage buckets) for the
retrained paper-HP TCompoundE backbones, three seeds each, computed from the
per-query filtered rank dumps that the five-arm runs already wrote.

Inputs
  results/local/tce_paper/<V>_s<seed>_test_ranks.npz
      keys: fact_id, direction, target, base, n_facts, q_stride, checkpoint_id,
            rank::<arm>|<k>|<tau>|<g1>|<g2>
  data/<DS>/{train,test}.pickle   (test row order == dump row order per direction block)

Outputs
  results/local/tce_paper/seen_3seed.json
  results/local/tce_paper/coverage_3seed.json
"""
import json
import os
import pickle
import sys

import numpy as np

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("DSR_ROOT", DEFAULT_ROOT)
sys.path.insert(0, os.path.join(ROOT, "code", "knn"))
from cache_scores import build_history as BUILD_HISTORY, raw_prior as RAW_PRIOR  # noqa: E402
import tkg_knn as TKG  # noqa: E402

MAKE_QUERIES = TKG.make_queries

OUT = os.path.join(ROOT, "results", "local", "tce_paper")
VARIANTS = {
    "ICEWS14": dict(ds="ICEWS14", stride=1, arms=("cp", "dr", "both")),
    "ICEWS05-15": dict(ds="ICEWS05-15", stride=1, arms=("cp", "dr", "both")),
    "GDELT_DCLEAN": dict(ds="GDELT", stride=1, arms=("cp", "dr", "both")),
}
SEEDS = (0, 1, 2)
N_ENT = 0
N_REL = 0


def mrr(r):
    return float(np.mean(1.0 / r.astype(np.float64)))


def load_dump(v, s):
    p = os.path.join(OUT, "%s_s%d_test_ranks.npz" % (v, s))
    if not os.path.exists(p):
        return None
    return np.load(p)


def arm_ranks(z):
    out = {}
    for k in z.files:
        if k.startswith("rank::"):
            arm = k.split("::", 1)[1].split("|")[0]
            out[arm] = z[k]
    out["base"] = z["base"]
    return out


def read_split(ds, split):
    with open(os.path.join(ROOT, "data", ds, "%s.pickle" % split), "rb") as f:
        obj = pickle.load(f)
    return np.asarray(obj)


def seen_mask(train, test, stride):
    """True when (s, r, t) of the query already appears in TRAIN."""
    tr = {(int(s), int(r), int(t)) for s, r, t in train[:, [0, 1, 3]]}
    keys = [(int(s), int(r), int(t)) for s, r, t in test[:, [0, 1, 3]]]
    m = np.array([k in tr for k in keys], dtype=bool)
    if stride > 1:
        half = len(test) // 2
        idx = np.concatenate([np.arange(0, half, stride), half + np.arange(0, half, stride)])
        return m[idx]
    return m


def main():
    seen_out, cov_out = {}, {}
    for v, cfg in VARIANTS.items():
        z0 = load_dump(v, SEEDS[0])
        if z0 is None:
            print("[skip] %s: no dump" % v)
            continue
        n_q = int(z0["base"].shape[0])
        stride = int(z0["q_stride"]) if "q_stride" in z0 else cfg["stride"]
        test = read_split(cfg["ds"], "test")
        train = read_split(cfg["ds"], "train")
        global N_ENT, N_REL
        N_REL = int(max(train[:, 1].max(), test[:, 1].max())) + 1  # R: pickles store forward relations only
        N_ENT = int(max(train[:, 0].max(), train[:, 2].max(),
                        test[:, 0].max(), test[:, 2].max())) + 1
        # the dumps are bidirectional: [forward block][reverse block], each of
        # length len(test) (already sub-sampled inside a block when stride > 1)
        half = len(test)
        if stride > 1:
            sub = np.concatenate([np.arange(0, half, stride), np.arange(0, half, stride)])
            test_sub = test[sub]
        else:
            test_sub = np.concatenate([test, test])

        assert len(test_sub) == n_q, (len(test_sub), n_q)
        mask = seen_mask(train, test_sub, 1)
        rows = []
        for s in SEEDS:
            z = load_dump(v, s)
            if z is None:
                continue
            r = arm_ranks(z)
            rows.append(dict(seed=s, r=r))
        if not rows:
            continue

        # ---- Table 18: seen vs unseen ------------------------------------
        groups = {}
        for name, m in (("seen", mask), ("unseen", ~mask)):
            per = []
            for row in rows:
                r = row["r"]
                d = mrr(r["both"][m]) - mrr(r["base"][m])
                per.append(dict(seed=row["seed"], n=int(m.sum()),
                                base=mrr(r["base"][m]), both=mrr(r["both"][m]), delta=d))
            tot = np.mean([p["delta"] for p in per])
            share = []
            for p in per:
                all_delta = [q for q in (p["delta"],)][0]
                share.append(0.0)
            groups[name] = dict(per_seed=per,
                                delta_mean=float(np.mean([p["delta"] for p in per])),
                                delta_sd=float(np.std([p["delta"] for p in per], ddof=1)) if len(per) > 1 else 0.0)
        # unseen contribution: per seed, unseen delta / (seen + unseen), then mean
        shares = []
        for row in rows:
            r = row["r"]
            ds_ = mrr(r["both"][mask]) - mrr(r["base"][mask])
            du_ = mrr(r["both"][~mask]) - mrr(r["base"][~mask])
            denom = ds_ + du_
            shares.append(float(du_ / denom) if abs(denom) > 1e-12 else 0.0)
        seen_out[v] = dict(n_directions=n_q, q_stride=stride,
                           n_seen=int(mask.sum()), n_unseen=int((~mask).sum()),
                           seen=groups["seen"], unseen=groups["unseen"],
                           unseen_share_per_seed=shares,
                           unseen_share_mean=float(np.mean(shares)),
                           unseen_share_sd=float(np.std(shares, ddof=1)) if len(shares) > 1 else 0.0)

        # ---- Table 19 upper: CP coverage buckets --------------------------
        # n_hist = number of distinct candidate entities that the query subject has
        # seen in TRAIN, across ALL relations (paper Eq. (6); identical for every arm
        # and every seed).  It must come from the same raw_prior() the CP arm uses --
        # bucketing by (s, r) gives the wrong buckets (2,862/6,268/36 instead of
        # 374/574/0), which is exactly the mistake this comment replaces.
        # query rows must be built exactly like tkg_knn.make_queries: the lhs block
        # predicts the subject, so its head is the OBJECT of the test fact and its
        # relation id is shifted by R.  Using the raw test rows for both blocks
        # over-counts history and gives 634/4322/12970 instead of 374/3754/13798.
        queries = MAKE_QUERIES(test, N_REL)
        if stride > 1:
            qh = len(test)
            qi = np.concatenate([np.arange(0, qh, stride), qh + np.arange(0, qh, stride)])
            queries = queries[qi]
        assert len(queries) == n_q, (len(queries), n_q)
        hist = BUILD_HISTORY(train)
        pri = RAW_PRIOR(queries[:, 0].astype(np.int64), queries[:, 1].astype(np.int64),
                        queries[:, 3].astype(np.int64), hist, N_REL, N_ENT,
                        30.0, 64.0)
        n_hist = (pri > 0).sum(axis=1).astype(np.int64)
        del pri
        buckets = dict(no_history=n_hist == 0, few_1_9=(n_hist >= 1) & (n_hist <= 9), many_10plus=n_hist >= 10)
        crows = {}
        for bname, bm in buckets.items():
            per = []
            for row in rows:
                r = row["r"]
                per.append(dict(seed=row["seed"], n=int(bm.sum()),
                                cp=mrr(r["cp"][bm]), dr=mrr(r["dr"][bm]),
                                both=mrr(r["both"][bm]), base=mrr(r["base"][bm])))
            if not per:
                continue

            def agg(k):
                a = np.array([p[k] for p in per])
                return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
            bmean, bsd = agg("base")
            cmean, csd = agg("cp")
            dmean, dsd = agg("dr")
            smean, ssd = agg("both")
            crows[bname] = dict(n=per[0]["n"], base=dict(mean=bmean, sd=bsd),
                                cp=dict(mean=cmean, sd=csd), dr=dict(mean=dmean, sd=dsd),
                                both=dict(mean=smean, sd=ssd),
                                both_minus_dr=dict(mean=smean - dmean, sd=float(np.std(
                                    [p["both"] - p["dr"] for p in per], ddof=1)) if len(per) > 1 else 0.0),
                                per_seed=per)
        cov_out[v] = dict(n_directions=n_q, q_stride=stride, buckets=crows)

        print("=== %s  n_q=%d stride=%d seen=%d unseen=%d unseen_share=%.3f" %
              (v, n_q, stride, seen_out[v]["n_seen"], seen_out[v]["n_unseen"],
               seen_out[v]["unseen_share_mean"]))
        for name in ("seen", "unseen"):
            g = seen_out[v][name]
            print("    %-7s delta %+0.6f +- %0.6f" % (name, g["delta_mean"], g["delta_sd"]))
        for bname, b in crows.items():
            print("    %-12s n=%6d cp %.4f dr %.4f both %.4f | both-dr %+0.6f" %
                  (bname, b["n"], b["cp"]["mean"], b["dr"]["mean"], b["both"]["mean"],
                   b["both_minus_dr"]["mean"]))

    json.dump(seen_out, open(os.path.join(OUT, "seen_3seed.json"), "w"), indent=1)
    json.dump(cov_out, open(os.path.join(OUT, "coverage_3seed.json"), "w"), indent=1)
    print("wrote seen_3seed.json and coverage_3seed.json")


if __name__ == "__main__":
    main()
