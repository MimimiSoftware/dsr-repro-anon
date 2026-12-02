"""Assemble the final 6x5 table with per-arm VALID-selected hyper-parameters."""
import json
import pathlib

L = pathlib.Path("results/local")


def load(p):
    return json.loads(pathlib.Path(p).read_text())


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


def dr_files(tag, gb):
    """gamma_boundary2 keeps flat files; gamma_boundary3 uses a directory."""
    short = tag.replace("TCompoundE", "TCE")
    if gb == "gamma_boundary2":
        return (L / f"gamma_boundary2_{tag}.json", L / f"gamma_boundary2_{tag}_test.json")
    return (L / gb / f"{short}_valid.json", L / gb / f"{short}_test.json")


def dr_value(tag, gb):
    pv, pt = dr_files(tag, gb)
    t = load(pt)
    if not pathlib.Path(pv).exists():
        # no stored VALID curve for this combo: fall back to the pick recorded in
        # the TEST file itself (grid identical, tie broken by VALID-1 in dr_only)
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
    ("ICEWS14_TeRDy", "gamma_boundary2"),
    ("ICEWS14_TCompoundE", "gamma_boundary3"),
    ("ICEWS05-15_TeRDy", "gamma_boundary2"),
    ("ICEWS05-15_TCompoundE", "gamma_boundary3"),
    ("GDELT_TeRDy", "gamma_boundary2"),
    ("GDELT_TCompoundE", "gamma_boundary3"),
]

rows = []
for tag, gb in TAGS:
    ab = load(L / "ablation6b" / f"{tag}_test.json")
    kn = load(L / "ablation6b" / f"{tag}_knn_only.json")
    base = ab["base"]["all"]
    _, cp, g1 = cp_value(tag)
    _, dr, g2 = dr_value(tag, gb)
    both = ab["picked"]["all"]
    pure = kn["evidence_only"][0]["all"]
    best = max(cp, dr, pure)
    rows.append(dict(tag=tag, n=ab.get("n_q"), base=base, cp=cp, dr=dr, both=both,
                     pure=pure, best=best, dv=both - best, g1=g1, g2=g2))

print(f"{'tag':22s} {'n':>7s} {'base':>7s} {'+CP':>7s} {'+DR':>7s} {'+CP+DR':>7s} "
      f"{'pure':>7s} {'best':>7s} {'both-best':>9s}  (g1, g2)")
for r in rows:
    print(f"{r['tag']:22s} {r['n']:>7d} {r['base']:.4f} {r['cp']:.4f} {r['dr']:.4f} "
          f"{r['both']:.4f} {r['pure']:.4f} {r['best']:.4f} {r['dv']:+.4f}  ({r['g1']}, {r['g2']})")

pathlib.Path("results/local/table5b.json").write_text(json.dumps(rows, indent=2))
print("\n[out] results/local/table5b.json")
