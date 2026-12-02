"""Assemble the 6x5 main table from post-arch-fix sources only.

TeRDy rows  : results/local/ablation6b/        (unaffected by the arch bug)
TCE rows    : results/local/tcefix/            (rerun with the correct TCompoundE class)
+CP         : results/local/freqbase/          (cp_only.py builds the model from cfg.model)
+DR         : gamma_boundary2_<tag>_test.json  (TeRDy)
              gamma_boundary3/<short>_test.json (TCE)
"""
import json
import pathlib

L = pathlib.Path("results/local")


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def block(tag):
    """Return (base, both, pure, n) for one combination."""
    if tag.endswith("TeRDy"):
        d = load(L / "ablation6b" / f"{tag}_test.json")
        kn = load(L / "ablation6b" / f"{tag}_knn_only.json")
    else:
        ds = tag.rsplit("_", 1)[0]
        d = load(L / "tcefix" / f"{ds}_TCE_s0_test.json")
        kn = load(L / "tcefix" / f"{ds}_TCE_s0_knn_only.json")
    return d["base"]["all"], d["picked"]["all"], kn["evidence_only"][0]["all"], d["n_q"]


def cp_value(tag):
    v = load(L / "freqbase" / f"{tag}_valid.json")
    t = load(L / "freqbase" / f"{tag}_test.json")
    vv = {x["name"]: x for x in v["variants"]}["cp_default"]
    tt = {x["name"]: x for x in t["variants"]}["cp_default"]
    g1 = vv["picked"]["g1"]
    for row in tt["grid"]:
        if row["g1"] == g1:
            return t["base"]["all"], row["all"], g1
    return t["base"]["all"], float("nan"), g1


def dr_value(tag):
    short = tag.replace("TCompoundE", "TCE")
    if tag.endswith("TeRDy"):
        pv, pt = L / f"gamma_boundary2_{tag}.json", L / f"gamma_boundary2_{tag}_test.json"
    else:
        pv, pt = L / "gamma_boundary3" / f"{short}_valid.json", L / "gamma_boundary3" / f"{short}_test.json"
    t = load(pt)
    if not pathlib.Path(pv).exists():
        p = t["picked"]
        return t["base"]["all"], p["all"], p["gamma"]
    v = load(pv)
    best_g, best_d = None, -9e9
    for row in v["grid"]:
        dv1 = row.get("dV1", row.get("v1", 0) - v["base"].get("v1", 0))
        if dv1 > best_d:
            best_d, best_g = dv1, row["gamma"]
    for row in t["grid"]:
        if row["gamma"] == best_g:
            return t["base"]["all"], row["all"], best_g
    return t["base"]["all"], float("nan"), best_g


TAGS = [
    "ICEWS14_TeRDy", "ICEWS14_TCompoundE",
    "ICEWS05-15_TeRDy", "ICEWS05-15_TCompoundE",
    "GDELT_TeRDy", "GDELT_TCompoundE",
]

rows = []
for tag in TAGS:
    base, both, pure, n = block(tag)
    cp_base, cp, g1 = cp_value(tag)
    dr_base, dr, g2 = dr_value(tag)
    best = max(cp, dr, pure)
    rows.append(dict(tag=tag, n=n, base=base, cp=cp, dr=dr, both=both, pure=pure,
                     best=best, dv=both - best, g1=g1, g2=g2,
                     dr_base=dr_base, cp_base=cp_base))

hdr = (f"{'tag':22s} {'n':>7s} {'base':>7s} {'+CP':>7s} {'+DR':>7s} {'+CP+DR':>7s} "
       f"{'pure':>7s} {'best':>7s} {'both-best':>9s}  (g1, g2)")
print(hdr)
for r in rows:
    print(f"{r['tag']:22s} {r['n']:>7d} {r['base']:.4f} {r['cp']:.4f} {r['dr']:.4f} "
          f"{r['both']:.4f} {r['pure']:.4f} {r['best']:.4f} {r['dv']:+.4f}  "
          f"({r['g1']}, {r['g2']})")

print("\nbase consistency (arm files vs backbone-only rerun):")
for r in rows:
    print(f"  {r['tag']:22s} table {r['base']:.6f} | cp {r['cp_base']:.6f} | dr {r['dr_base']:.6f}")

pathlib.Path("results/local/table5c.json").write_text(json.dumps(rows, indent=2))
print("\n[out] results/local/table5c.json")
