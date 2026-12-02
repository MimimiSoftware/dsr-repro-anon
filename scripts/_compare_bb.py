"""Before/after comparison: old preset TCompoundE vs paper-config TCompoundE."""
import json
import statistics as st

L = "results/local/"


def clean(ds, bb):
    d = json.load(open(L + "clean/%s_%s_test.json" % (ds, bb)))
    a = d["arms"]

    def one(arm):
        v = a[arm]
        return v[0] if isinstance(v, list) else v

    base = d["base"]["all"]
    cp = one("cp")["all"]
    dr = one("dr")["all"]
    both = one("both")["all"]
    pure = one("pure")["all"]
    best = max([(cp, "CP"), (dr, "DR"), (pure, "pure"), (base, "base")])
    return dict(base=base, cp=cp, dr=dr, both=both, pure=pure,
                delta_best=both - best[0], best_name=best[1])


OLD = {}
for ds, bb, key in [("ICEWS14", "TeRDy", "ICEWS14/TeRDy"),
                    ("ICEWS14", "TCompoundE", "ICEWS14/TCE"),
                    ("ICEWS05-15", "TeRDy", "ICEWS05-15/TeRDy"),
                    ("ICEWS05-15", "TCompoundE", "ICEWS05-15/TCE"),
                    ("GDELT", "TeRDy", "GDELT/TeRDy"),
                    ("GDELT", "TCompoundE", "GDELT/TCE")]:
    OLD[key] = clean(ds, bb)

GDELT_ISO_TEST = {"TCompoundE": 0.009822, "TeRDy": 0.012694}
OLD_ISO = {}
for r in json.load(open(L + "review/isolation.json"))["rows"]:
    bb = "TCE" if r["backbone"] == "TCompoundE" else "TeRDy"
    t = r.get("test")
    val = t["cp_marginal"] if t else GDELT_ISO_TEST[r["backbone"]]
    OLD_ISO["%s/%s" % (r["dataset"], bb)] = val

NEW = json.load(open(L + "tce_paper/six_rows_summary.json"))
NEW_ISO_V = json.load(open(L + "tce_paper/iso_valid_summary.json"))
NEW_ISO_T = json.load(open(L + "tce_paper/iso_test_summary.json"))

print("=== OLD (preset rank2000, seed0, tab:clean ordering) ===")
for k in OLD:
    v = OLD[k]
    print("%-18s base %.4f cp %.4f dr %.4f both %.4f pure %.4f | dBest %+.4f (%-4s) | iso_TEST %+.6f"
          % (k, v["base"], v["cp"], v["dr"], v["both"], v["pure"], v["delta_best"],
             v["best_name"], OLD_ISO.get(k, float("nan"))))

print()
print("=== NEW (paper hp, 3 seeds) ===")
for v_ in ["ICEWS14", "ICEWS05-15", "GDELT_PUB", "GDELT_DCLEAN"]:
    rows = NEW[v_]
    m = {k: st.mean([r[k] for r in rows]) for k in ("base", "cp", "dr", "both", "pure", "delta")}
    iv = NEW_ISO_V[v_]
    print("%-14s base %.4f cp %.4f dr %.4f both %.4f pure %.4f | dBest %+.4f | isoV1 %+.6f isoV2 %+.6f isoALL %+.6f | isoT %s"
          % (v_, m["base"], m["cp"], m["dr"], m["both"], m["pure"], m["delta"],
             st.mean([r["jv1"] - r["ov1"] for r in iv]),
             st.mean([r["jv2"] - r["ov2"] for r in iv]),
             st.mean([r["jall"] - r["oall"] for r in iv]),
             ("%+.6f" % NEW_ISO_T[v_]) if v_ in NEW_ISO_T else "running"))
