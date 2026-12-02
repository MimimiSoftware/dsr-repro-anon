"""H@1/3/10 for every arm of every variant, straight from the per-query rank dumps.

No GPU and no checkpoints needed: the dumps hold one filtered rank per query per arm,
so H@k is just the fraction of ranks <= k.  Writes
results/local/tce_paper/hk_all_arms.json plus a printable table.

Bidirectional dumps: each arm's rank array is already length n_directions
(= 2 x n_facts), so the per-direction means are averaged implicitly.
"""
import glob
import json
import os
import re

import numpy as np

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("DSR_ROOT", DEFAULT_ROOT)
DUMP_DIR = os.path.join(ROOT, "results/local/tce_paper")
OUT = os.path.join(DUMP_DIR, "hk_all_arms.json")

# (variant label, key prefix in the dump file)
VARIANTS = [
    ("ICEWS14/TCompoundE", "ICEWS14"),
    ("ICEWS05-15/TCompoundE", "ICEWS05-15"),
    ("GDELT(D-clean)/TCompoundE", "GDELT_DCLEAN"),
    ("GDELT(public)/TCompoundE", "GDELT_PUB"),
    ("ICEWS14/TNTComplEx", "TNT_ICEWS14"),
    ("ICEWS05-15/TNTComplEx", "TNT_ICEWS05-15"),
    ("GDELT(D-clean)/TNTComplEx", "TNT_GDELT_DCLEAN"),
    ("GDELT(public)/TNTComplEx", "TNT_GDELT_PUB"),
]
SEEDS = (0, 1, 2)


def stats(r):
    r = r.astype(np.float64)
    return dict(n=int(r.size), mrr=float(np.mean(1.0 / r)),
                h1=float(np.mean(r <= 1)), h3=float(np.mean(r <= 3)),
                h10=float(np.mean(r <= 10)))


def load(tag, s):
    p = os.path.join(DUMP_DIR, "%s_s%d_test_ranks.npz" % (tag, s))
    if not os.path.exists(p):
        return None
    z = np.load(p)
    arms = {}
    for k in z.files:
        if k.startswith("rank::"):
            arms[k.split("::", 1)[1].split("|")[0]] = z[k]
    arms["backbone"] = z["base"]
    return arms


def mean_sd(vals):
    if len(vals) == 1:
        return vals[0], 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


out, rows = {}, []
for label, tag in VARIANTS:
    per = {}
    for s in SEEDS:
        arms = load(tag, s)
        if arms is None:
            continue
        for arm, r in arms.items():
            per.setdefault(arm, []).append(stats(r))
    if not per:
        continue
    rec = {}
    for arm, lst in per.items():
        rec[arm] = dict(
            n_seeds=len(lst), n=lst[0]["n"],
            mrr=mean_sd([x["mrr"] for x in lst]),
            h1=mean_sd([x["h1"] for x in lst]),
            h3=mean_sd([x["h3"] for x in lst]),
            h10=mean_sd([x["h10"] for x in lst]),
        )
    out[label] = rec
    rows.append((label, rec))

json.dump(out, open(OUT, "w"), indent=1)

order = ["backbone", "cp", "dr", "both", "pure"]
print("%-26s %-9s %-17s %-17s %-17s %-17s" % ("variant", "seeds", "backbone MRR/H@1", "DSR MRR/H@1",
                                              "DSR H@3", "DSR H@10"))
for label, rec in rows:
    b = rec["backbone"]
    d = rec["both"]
    print("%-26s %-9d %.6f/%.4f   %.6f/%.4f   %.4f   %.4f" % (
        label, d["n_seeds"], b["mrr"][0], b["h1"][0], d["mrr"][0], d["h1"][0], d["h3"][0], d["h10"][0]))

print()
print("full table (mean over available seeds; sd in the JSON):")
for label, rec in rows:
    print("== %s" % label)
    for arm in order:
        if arm not in rec:
            continue
        x = rec[arm]
        print("   %-9s MRR %.6f  H@1 %.4f  H@3 %.4f  H@10 %.4f" % (
            arm, x["mrr"][0], x["h1"][0], x["h3"][0], x["h10"][0]))
print()
print("wrote", OUT)
