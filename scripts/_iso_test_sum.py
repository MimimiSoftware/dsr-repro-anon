import json
import os
import statistics as st

ROOT = "/root/dsr/results/local/tce_paper/"
VARIANTS = ["ICEWS14", "ICEWS05-15", "GDELT_PUB", "GDELT_DCLEAN"]


def get_arm(d, arm):
    a = d["arms"][arm]
    return a[0] if isinstance(a, list) else a


print("%-14s %-5s %-9s %-9s %-9s" % ("variant", "seed", "joint", "CP-off", "delta_TEST"))
summary = {}
for v in VARIANTS:
    rows = []
    for s in (0, 1, 2):
        jp = ROOT + "%s_s%d_test.json" % (v, s)
        op = ROOT + "iso_%s_s%d.json" % (v, s)
        if not (os.path.exists(jp) and os.path.exists(op)):
            continue
        j = get_arm(json.load(open(jp)), "both")["all"]
        o = get_arm(json.load(open(op)), "both")["all"]
        rows.append((s, j, o, j - o))
        print("%-14s s%-4d %-9.6f %-9.6f %+9.6f" % (v, s, j, o, j - o))
    if rows:
        d = st.mean([r[3] for r in rows])
        summary[v] = d
        print("%-14s %-5s %-9s %-9s %+9.6f  (n=%d)" % (v, "MEAN", "", "", d, len(rows)))
    print("")
json.dump(summary, open("/root/dsr/results/local/tce_paper/iso_test_summary.json", "w"), indent=1)
print("wrote iso_test_summary.json")
