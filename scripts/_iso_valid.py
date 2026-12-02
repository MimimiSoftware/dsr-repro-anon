import json
import statistics as st

ROOT = "/root/dsr/results/local/tce_paper/"
VARIANTS = ["ICEWS14", "ICEWS05-15", "GDELT_PUB", "GDELT_DCLEAN"]


def fmt(x):
    return "%+.6f" % x


out = {}
for v in VARIANTS:
    rows = []
    for s in (0, 1, 2):
        d = json.load(open(ROOT + "%s_s%d_valid.json" % (v, s)))
        arms = d["arms"]
        pick = d["picks"]["both"]
        k, tau, g1, g2 = pick["k"], pick["tau"], pick["g1"], pick["g2"]
        joint = None
        off = None
        for c in arms["both"]:
            if c["k"] != k or c["tau"] != tau:
                continue
            if c["g1"] == g1 and c["g2"] == g2:
                joint = c
            if c["g1"] == 0 and c["g2"] == g2:
                off = c
        assert joint is not None and off is not None, (v, s, k, tau, g1, g2)
        rows.append(dict(s=s, k=k, tau=tau, g1=g1, g2=g2,
                         jv1=joint["v1"], jv2=joint["v2"], jall=joint["all"],
                         ov1=off["v1"], ov2=off["v2"], oall=off["all"]))
    out[v] = rows
    print("=== %s (paired ablation on VALID: same k/tau/gamma_DR, only gamma_CP -> 0)" % v)
    print("  %-4s %-28s %-9s %-9s %-9s" % ("seed", "joint (k,tau,g1,g2)", "dV1", "dV2", "dALL"))
    for r in rows:
        print("  s%-3d %-28s %-9s %-9s %-9s" %
              (r["s"], "k=%s tau=%s g1=%s g2=%s" % (r["k"], r["tau"], r["g1"], r["g2"]),
               fmt(r["jv1"] - r["ov1"]), fmt(r["jv2"] - r["ov2"]), fmt(r["jall"] - r["oall"])))
    print("  MEAN %-28s %-9s %-9s %-9s" %
          ("", fmt(st.mean([r["jv1"] - r["ov1"] for r in rows])),
           fmt(st.mean([r["jv2"] - r["ov2"] for r in rows])),
           fmt(st.mean([r["jall"] - r["oall"] for r in rows]))))
    print("")

json.dump(out, open(ROOT + "iso_valid_summary.json", "w"), indent=1)
print("wrote iso_valid_summary.json")
