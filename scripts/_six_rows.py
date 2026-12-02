"""Six-row (now nine-row) five-arm summary in one JSON.

Reads the five-arm TEST outputs written by scripts/_remote_five_arms.sh and prints
per-seed and mean rows for every backbone variant that has results on disk.
Variants present with fewer than three seeds (the GDELT TNT cells are seed0 only)
are reported as-is; the mean is then over whatever seeds exist.
"""
import json
import os
import statistics as st

ROOT = os.path.join(
    os.environ.get("DSR_ROOT",
                   os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "local", "tce_paper",
)

VARIANTS = [
    "ICEWS14", "ICEWS05-15", "GDELT_PUB", "GDELT_DCLEAN",
    "TNT_ICEWS14", "TNT_ICEWS05-15", "TNT_GDELT_PUB", "TNT_GDELT_DCLEAN",
]


def load(v, s, suffix):
    p = os.path.join(ROOT, "%s_s%d_test%s.json" % (v, s, suffix))
    return json.load(open(p))


out = {}
for v in VARIANTS:
    per = []
    for s in (0, 1, 2):
        if not os.path.exists(os.path.join(ROOT, "%s_s%d_test.json" % (v, s))):
            continue
        t = load(v, s, "")
        pp = load(v, s, "_pure")
        sh = load(v, s, "_shuffled")
        a = t["arms"]
        base = t["base"]["all"]
        cp = a["cp"][0]["all"]
        dr = a["dr"][0]["all"]
        both = a["both"][0]["all"]
        # the pure-retrieval arm must use the VALID-1 selected (k,tau), which is
        # what clean_eval re-evaluated on TEST; knn_only's first entry is just the
        # first grid point (k=128,tau=0.05) and understates pure by 0.003-0.007.
        pure = a["pure"][0]["all"] if t.get("arms", {}).get("pure") else pp["evidence_only"][0]["all"]
        cands = [(cp, "cp"), (dr, "dr"), (pure, "pure"), (base, "base")]
        best, bestname = max(cands)
        shuf = sh["arms"]["both"][0]["all"]
        cfg = t["picks"]["both"]
        per.append(dict(s=s, base=base, cp=cp, dr=dr, both=both, pure=pure,
                        delta=both - best, best=bestname, shuf=shuf,
                        cfg="k=%s tau=%s g1=%s g2=%s" % (cfg["k"], cfg["tau"], cfg["g1"], cfg["g2"]),
                        n_directions=t.get("n_directions")))
    if not per:
        print("=== %s  (no result yet)" % v)
        continue
    out[v] = per

    def m(k):
        return st.mean([p[k] for p in per])

    def sd(k):
        return st.stdev([p[k] for p in per]) if len(per) > 1 else 0.0

    print("=== %s  n_directions=%s  seeds=%d" % (v, per[0]["n_directions"], len(per)))
    for p in per:
        print("  s%d base %.6f cp %.6f dr %.6f both %.6f pure %.6f | DSR-best %+0.6f (best %s) | shuf %.4f | %s"
              % (p["s"], p["base"], p["cp"], p["dr"], p["both"], p["pure"], p["delta"], p["best"],
                 p["shuf"], p["cfg"]))
    print("  MEAN base %.6f+-%.6f cp %.6f dr %.6f both %.6f+-%.6f pure %.6f | delta %+0.6f+-%0.6f"
          % (m("base"), sd("base"), m("cp"), m("dr"), m("both"), sd("both"), m("pure"), m("delta"), sd("delta")))
    print("")

json.dump(out, open(os.path.join(ROOT, "six_rows_summary.json"), "w"), indent=1)
print("wrote six_rows_summary.json")
