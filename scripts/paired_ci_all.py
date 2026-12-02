"""Paired bootstrap CI and rank-change counts for every variant, seed by seed.

Driver around code/knn/paired_stats.py: for each (variant, seed) it compares the
dual-source arm against the best single arm *on the same dump*, so the join is
strictly paired (fact-level bootstrap, the two directions of a fact are twins and
are averaged first).  Writes one report per (variant, seed) under
results/local/tce_paper/paired/ and a combined paired_ci_all.json.
"""
import json
import os
import subprocess
import sys

import numpy as np

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("DSR_ROOT", DEFAULT_ROOT)
OUT = os.path.join(ROOT, "results/local/tce_paper")
VARIANTS = [
    ("ICEWS14", "ICEWS14"), ("ICEWS05-15", "ICEWS05-15"),
    ("GDELT(D-clean)", "GDELT_DCLEAN"), ("GDELT(public)", "GDELT_PUB"),
    ("ICEWS14/TNT", "TNT_ICEWS14"), ("ICEWS05-15/TNT", "TNT_ICEWS05-15"),
    ("GDELT(D-clean)/TNT", "TNT_GDELT_DCLEAN"), ("GDELT(public)/TNT", "TNT_GDELT_PUB"),
]
SEEDS = (0, 1, 2)


def arm_mrrs(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.startswith("rank::"):
            out[k.split("::", 1)[1].split("|")[0]] = float(np.mean(1.0 / z[k].astype(np.float64)))
    out["backbone"] = float(np.mean(1.0 / z["base"].astype(np.float64)))
    return out


def main():
    res, rows = {}, []
    for label, tag in VARIANTS:
        per = []
        for s in SEEDS:
            dump = os.path.join(OUT, "%s_s%d_test_ranks.npz" % (tag, s))
            if not os.path.exists(dump):
                continue
            scores = arm_mrrs(dump)
            # best single arm = strongest arm other than the fused one
            best = max(((k, v) for k, v in scores.items() if k != "both"), key=lambda kv: kv[1])[0]
            outp = os.path.join(OUT, "paired", "%s_s%d_vs_%s.json" % (tag, s, best))
            os.makedirs(os.path.dirname(outp), exist_ok=True)
            cmd = [sys.executable, os.path.join(ROOT, "code/knn/paired_stats.py"),
                   "--a", dump, "--b", dump, "--arm-a", "both", "--arm-b", best,
                   "--boot", "5000", "--seed", "20261111", "--out", outp]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0:
                tail = (run.stderr.strip().splitlines() or ["?"])[-1]
                print("[warn] %s s%d: %s" % (tag, s, tail))
                continue
            if not os.path.exists(outp):
                print("[warn] %s s%d: no report written" % (tag, s))
                continue
            d = json.load(open(outp, encoding="utf-8"))
            st = d["stats"]
            per.append(dict(seed=s, best=best, report=os.path.relpath(outp, ROOT),
                            mrr_both=st["mrr_a"], mrr_best=st["mrr_b"], delta=st["delta"],
                            improved=st["improved"], degraded=st["degraded"],
                            unchanged=st["unchanged"], ci95=d["bootstrap"]["ci95"],
                            p_positive=d["bootstrap"]["p_positive"]))
        if not per:
            continue
        res[label] = per
        rows.append((label, per[0]["best"], per))

    json.dump(res, open(os.path.join(OUT, "paired_ci_all.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("%-20s %-6s %-26s %-24s %s" % ("variant", "vs", "delta per seed", "95% CI per seed", "improved/degraded"))
    for label, best, per in rows:
        print("%-20s %-6s %-26s %-24s %s" % (
            label, best,
            " ".join("%+.5f" % p["delta"] for p in per),
            " ".join("[%+.4f,%+.4f]" % tuple(p["ci95"]) for p in per),
            " ".join("%d/%d" % (p["improved"], p["degraded"]) for p in per)))
    print("\nwrote paired_ci_all.json")


if __name__ == "__main__":
    main()
