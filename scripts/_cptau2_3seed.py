"""Table 12(a) / Figure 5(b): three-seed summary of the D-clean tau_CP x beta sweep."""
import json
import os
import statistics as st

OUT = "/root/dsr/results/local/review"
SEEDS = (0, 1, 2)


def load_summary(s):
    name = "cptau2_dclean_summary.json" if s == 0 else "cptau2_dclean_s%d_summary.json" % s
    return json.load(open(os.path.join(OUT, name)))


def main():
    per = {s: load_summary(s) for s in SEEDS}
    bases = {s: per[s]["base_test"] for s in SEEDS}
    names = [r["name"] for r in per[0]["rows"]]
    rows = []
    for n in names:
        gains, tests = [], []
        tau = beta = None
        for s in SEEDS:
            r = [x for x in per[s]["rows"] if x["name"] == n][0]
            tau, beta = r["tau"], r["beta"]
            tests.append(r["test"])
            gains.append(r["gain"])
        rows.append(dict(name=n, tau=tau, beta=beta,
                         test_mean=st.mean(tests),
                         test_sd=st.stdev(tests) if len(tests) > 1 else 0.0,
                         gain_mean=st.mean(gains),
                         gain_sd=st.stdev(gains) if len(gains) > 1 else 0.0,
                         per_seed_gain=gains))
    out = dict(n_seeds=len(SEEDS), base_test_per_seed=bases,
               base_test_mean=st.mean(bases.values()),
               base_test_sd=st.stdev(bases.values()) if len(bases) > 1 else 0.0,
               n_q_test=31546, note="D-clean GDELT, q_stride=16, TeRDy rank 6000",
               rows=rows)
    json.dump(out, open(os.path.join(OUT, "cptau2_dclean_3seed_summary.json"), "w"), indent=1)
    print("base test %.6f +- %.6f over %d seeds (n_q=%d)" %
          (out["base_test_mean"], out["base_test_sd"], len(SEEDS), out["n_q_test"]))
    print("%-13s %-5s %-5s %-9s %-9s %-9s" % ("variant", "tau", "beta", "TEST", "sd", "gain"))
    for r in rows:
        print("%-13s %-5g %-5g %-9.6f %-9.6f %+0.6f" %
              (r["name"], r["tau"], r["beta"], r["test_mean"], r["test_sd"], r["gain_mean"]))


if __name__ == "__main__":
    main()
