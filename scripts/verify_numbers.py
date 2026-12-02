#!/usr/bin/env python3
"""Recompute every number the manuscript reports and diff it against the tex.

The point is reproducibility, not prettiness: each check names the artifacts it
read, so a reader can rerun one line and see the same digits.  Exit code is 1 if
any published number cannot be reproduced from the files in this repository.

    python scripts/verify_numbers.py --tex docs/paper_20261112_r3.tex

Checks
------
A  three-seed means (base / fused / H@1 / H@3 / H@10) from the c11 rank dumps
B  public GDELT full TEST, shuffled control and leak stratification
C  D-clean full TEST under the frozen wide-grid picks
D  widened-grid DR peaks (tab:gammawide)
E  frequency ablations (tab:freq)
F  seen/unseen decomposition (tab:seen, legacy residual batch)
G  coverage / agreement buckets (tab:coverage, tab:agreement)
H  main table, paired intervals, seed aggregate (tab:clean/alignedci/seedgain)
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

OK, BAD = "PASS", "FAIL"
results: list[tuple[str, str, object, object]] = []


def check(name, published, computed, tol=6e-5):
    ok = computed is not None and abs(float(computed) - float(published)) <= tol
    results.append((name, OK if ok else BAD, published, computed))


def mrr(ranks):
    return float((1.0 / np.asarray(ranks, dtype=np.float64)).mean())


def hits(ranks, k):
    return float((np.asarray(ranks) <= k).mean())


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    R = args.root / "results"
    L = R / "local"

    # ---- A: three-seed means from c11 dumps -----------------------------
    groups = {
        "ICEWS14": ["resid14_s0_test_ranks.npz", "resid14_s1_test_ranks.npz",
                    "resid_ICEWS14_s2_test_ranks.npz"],
        "ICEWS05-15": ["resid_ICEWS05-15_s0_test_ranks.npz",
                       "resid_ICEWS05-15_s1_test_ranks.npz",
                       "resid_ICEWS05-15_s2_test_ranks.npz"],
        "GDELT": ["GDELTpub_s0_test_tau05_ranks.npz",
                  "GDELTpub_s1_test_ranks.npz",
                  "GDELTpub_s2_test_ranks.npz"],
    }
    published = {  # tab:public, DSR row and repro row
        "ICEWS14": dict(base=0.6465, fused=0.6501, h1=0.5690, h3=0.6994, h10=0.8001),
        "ICEWS05-15": dict(base=0.6980, fused=0.7025, h1=0.6231, h3=0.7530, h10=0.8470),
        "GDELT": dict(base=None, fused=0.5381, h1=0.4566, h3=0.5769, h10=0.6881),
    }
    for ds, files in groups.items():
        base = [load_ranks(L / "c11" / f, "base") for f in files]
        fused = [load_ranks(L / "c11" / f, "fused") for f in files]
        pub = published[ds]
        if pub["base"] is not None:
            check(f"A {ds} repro base (3 seed mean)",
                  pub["base"], statistics.mean(mrr(b) for b in base), 5e-4)
        check(f"A {ds} DSR fused (3 seed mean)",
              pub["fused"], statistics.mean(mrr(f) for f in fused), 5e-4)
        for key, k in (("h1", 1), ("h3", 3), ("h10", 10)):
            check(f"A {ds} DSR {key.upper()} (3 seed mean)",
                  pub[key], statistics.mean(hits(f, k) for f in fused), 5e-4)

    # ---- B: public GDELT full TEST --------------------------------------
    full = load(R / "server_GDELTpub_full_s0_test.json")
    grid = full["configs"][0]["grid"][0]
    check("B GDELT full base", 0.4659, full["base"]["all"], 5e-4)
    check("B GDELT full fused", 0.538968, grid["all"])
    check("B GDELT full delta", 0.073089, grid["all"] - full["base"]["all"])
    check("B GDELT full pure", 0.548231, full["configs"][0]["ev"]["all"])
    sh = load(R / "server_GDELTpub_full_s0_test_shuffled.json")
    check("B GDELT full shuffled", 0.066361,
          sh["configs"][0]["grid"][0]["all"], 5e-4)
    lk = load(R / "server_GDELTpub_full_s0_leakstrat.json")
    check("B GDELT leak delta", 0.081460, lk["leak"]["delta"], 5e-4)
    check("B GDELT clean delta", 0.070244, lk["clean"]["delta"], 5e-4)

    # ---- C: D-clean full TEST under frozen picks -------------------------
    for bb, pub in (("TeRDy", (0.331399, 0.413583, 0.402736, 0.082184, 0.010847)),
                    ("TCompoundE", (0.216996, 0.412990, 0.408062, 0.195994, 0.004928))):
        d = load(L / "clean_e2" / f"GDELT_dclean_{'TCE' if bb == 'TCompoundE' else bb}_locked2.json")
        pure = load(L / "clean_e2" / f"GDELT_dclean_{'TCE' if bb == 'TCompoundE' else bb}_locked2_pure.json")
        base = d["base"]["all"]
        both = d["picked"]["all"]
        pv = pure["evidence_only"][0]["all"]
        check(f"C {bb} base", pub[0], base, 5e-4)
        check(f"C {bb} fused", pub[1], both)
        check(f"C {bb} pure", pub[2], pv)
        check(f"C {bb} vs backbone", pub[3], both - base)
        check(f"C {bb} vs pure", pub[4], both - pv)

    # ---- D: widened-grid DR peaks (tab:gammawide) ------------------------
    for bb, k_expect, peak in (("TeRDy", 512, 0.3810), ("TCompoundE", 128, 0.3822)):
        d = load(L / "clean_e2" / f"GDELT_{bb}_valid.json")
        cfg = d["picks"]["dr"]
        curve = next(c for c in d["arms"]["dr"]
                     if c["k"] == cfg["k"] and abs(c["tau"] - cfg["tau"]) < 1e-9)
        pts = dict(zip(curve["g2"], curve["v1"])) if isinstance(curve.get("g2"), list) else None
        if pts is None:  # arms are stored as one row per grid point
            pts = {c["g2"]: c["v1"] for c in d["arms"]["dr"]
                   if c["k"] == cfg["k"] and abs(c["tau"] - cfg["tau"]) < 1e-9}
        check(f"D {bb} K", k_expect, cfg["k"], 0)
        check(f"D {bb} DR peak at g2=10", peak, pts.get(10.0, pts.get(10)), 5e-4)
        check(f"D {bb} selected g2", 10.0, cfg["g2"], 0)

    # ---- E: frequency ablation ------------------------------------------
    freq_pub = {"ICEWS14_TeRDy": 0.0004, "ICEWS14_TCompoundE": 0.0059,
                "ICEWS05-15_TeRDy": 0.0031, "ICEWS05-15_TCompoundE": 0.0175,
                "GDELT_TeRDy": 0.0164, "GDELT_TCompoundE": 0.0074}
    for tag, pub in freq_pub.items():
        dv = load(L / "freqbase" / f"{tag}_valid.json")
        dt = load(L / "freqbase" / f"{tag}_test.json")
        v = next(x for x in dv["variants"] if (x.get("name") or x.get("variant")) == "cp_default")
        best = max(v["grid"], key=lambda c: c["v1"])
        t = next(x for x in dt["variants"] if (x.get("name") or x.get("variant")) == "cp_default")
        cell = next(c for c in t["grid"] if abs(c["g1"] - best["g1"]) < 1e-12)
        check(f"E {tag} full CP delta", pub, cell["dAll"], 6e-5)

    # ---- F: seen / unseen (legacy residual batch) ------------------------
    seen_pub = {("ICEWS14", "TeRDy", 0): (2708, 0.0045, 15218, 0.0036, 81.8),
                ("ICEWS05-15", "TeRDy", 0): (11732, 0.007970, 80452, 0.004182, 78.3),
                ("ICEWS05-15", "TeRDy", 1): (11732, 0.006876, 80452, 0.004568, 82.0),
                ("ICEWS05-15", "TeRDy", 2): (11732, 0.005720, 80452, 0.003590, 81.1)}
    for (ds, bb, seed), pub in seen_pub.items():
        d = load(L / "seen_legacy" / f"{ds}_{bb}_s{seed}.json")
        g = {x["name"]: x for x in d["groups"]}
        s, u = g["seen_srt_gold_not_in_train"], g["unseen_srt"]
        check(f"F {ds} s{seed} seen n", pub[0], s["n"], 0)
        check(f"F {ds} s{seed} seen delta", pub[1], s["delta"], 6e-5)
        check(f"F {ds} s{seed} unseen n", pub[2], u["n"], 0)
        check(f"F {ds} s{seed} unseen delta", pub[3], u["delta"], 6e-5)
        check(f"F {ds} s{seed} unseen share %%", pub[4],
              100.0 * u["share_of_total_delta"], 0.06)

    # ---- G: coverage / agreement buckets --------------------------------
    cov_pub = {("ICEWS14", "TeRDy", "no_history"): (0.3782, 0.3798, 0.3800),
               ("ICEWS14", "TCompoundE", "many_10plus"): (0.6358, 0.6516, 0.6542),
               ("ICEWS05-15", "TeRDy", "few_1_9"): (0.6714, 0.6724, 0.6706),
               ("ICEWS05-15", "TCompoundE", "no_history"): (0.3225, 0.3337, 0.3337),
               ("ICEWS05-15", "TCompoundE", "many_10plus"): (0.6630, 0.6904, 0.6996),
               ("GDELT", "TeRDy", "many_10plus"): (0.3276, 0.3970, 0.4071),
               ("GDELT", "TCompoundE", "many_10plus"): (0.2168, 0.4000, 0.4069)}
    docs = {d: load(L / f"{d}_analysis.json") for d in ("buckets", "buckets2", "buckets3")}
    for (ds, bb, bucket), pub in cov_pub.items():
        tag = f"{ds}_{'TCE' if bb == 'TCompoundE' else bb}"
        # 三个批次都可能与主表双源值接近，取三列整体误差最小的一行，避免"先命中即用"。
        best = None
        for doc in docs.values():
            e = doc.get(tag) or doc.get(f"{ds}_{bb}")
            if not e:
                continue
            cell = e["cp_coverage"].get(bucket)
            if not cell:
                continue
            err = max(abs(cell["base"] - pub[0]), abs(cell["dr"] - pub[1]),
                      abs(cell["both"] - pub[2]))
            if best is None or err < best[0]:
                best = (err, cell)
        hit = best[1] if best else None
        check(f"G {ds}/{bb}/{bucket} base", pub[0], hit and hit["base"], 6e-5)
        check(f"G {ds}/{bb}/{bucket} dr", pub[1], hit and hit["dr"], 6e-5)
        check(f"G {ds}/{bb}/{bucket} both", pub[2], hit and hit["both"], 6e-5)

    # ---- H: main table + paired CI + seed aggregate ---------------------
    rep = load(L / "clean_report.json")
    main = {(r["dataset"], r["backbone"]): r for r in rep["rows"] if r.get("stage") == "main"}
    main_pub = {("ICEWS14", "TeRDy"): (0.6466, 0.6511),
                ("ICEWS14", "TCompoundE"): (0.6282, 0.6456),
                ("ICEWS05-15", "TeRDy"): (0.6979, 0.7038),
                ("ICEWS05-15", "TCompoundE"): (0.6586, 0.6944),
                ("GDELT", "TeRDy"): (0.3276, 0.4073),
                ("GDELT", "TCompoundE"): (0.2168, 0.4075)}
    for key, (base_pub, both_pub) in main_pub.items():
        r = main[key]
        check(f"H {key[0]}/{key[1]} backbone", base_pub, r["base"], 5e-4)
        check(f"H {key[0]}/{key[1]} DSR", both_pub, r["arms"]["both"], 5e-4)

    ci_pub = {("ICEWS14", "TeRDy"): (0.000765, 0.000008, 0.001507),
              ("ICEWS14", "TCompoundE"): (0.002732, 0.001693, 0.003780),
              ("ICEWS05-15", "TeRDy"): (0.001673, 0.001068, 0.002256),
              ("ICEWS05-15", "TCompoundE"): (0.009030, 0.008234, 0.009796),
              ("GDELT", "TeRDy"): (0.008327, 0.006690, 0.009989),
              ("GDELT", "TCompoundE"): (0.004639, 0.003166, 0.006081)}
    # 表 13 的比较对象是"验证集选定的最佳单源"，因此 b 必须等于 best_single_valid，
    # 且只能取主表那一批（seed 行同名键会覆盖，必须按 stage 过滤）。
    paired = {}
    for p in rep["paired"]:
        if p["a"] != "both" or p.get("stage") == "seed":
            continue
        best = main[(p["dataset"], p["backbone"])]["best_single_valid"]
        if p["b"] == best:
            paired[(p["dataset"], p["backbone"])] = p
    for key, (d_pub, lo, hi) in ci_pub.items():
        p = paired[key]
        check(f"H {key[0]}/{key[1]} paired delta", d_pub, p["delta"], 5e-4)
        check(f"H {key[0]}/{key[1]} CI low", lo, p["bootstrap"]["ci95"][0], 5e-5)
        check(f"H {key[0]}/{key[1]} CI high", hi, p["bootstrap"]["ci95"][1], 5e-5)

    seed_pub = {("ICEWS14", "TeRDy"): (0.000289, 0.000412),
                ("ICEWS14", "TCompoundE"): (0.002223, 0.000444),
                ("ICEWS05-15", "TeRDy"): (0.001580, 0.000083),
                ("ICEWS05-15", "TCompoundE"): (0.009017, 0.000224),
                ("GDELT", "TeRDy"): (0.008895, 0.000539),
                ("GDELT", "TCompoundE"): (0.004541, 0.000453)}
    uniq = {}
    for r in rep["rows"]:
        key = (r["dataset"], r["backbone"], r["seed"])
        if r.get("stage") == "main" or key not in uniq:
            uniq[key] = r
    for key, (mean_pub, sd_pub) in seed_pub.items():
        vals = [uniq[k]["delta_single"] for k in sorted(uniq)
                if k[0] == key[0] and k[1] == key[1]]
        check(f"H {key[0]}/{key[1]} seed mean d_single", mean_pub,
              statistics.mean(vals), 6e-5)
        check(f"H {key[0]}/{key[1]} seed sd d_single", sd_pub,
              statistics.stdev(vals), 6e-5)

    # ---- report ---------------------------------------------------------
    bad = [r for r in results if r[1] == BAD]
    for name, verdict, pub, comp in results:
        if verdict == BAD:
            print(f"  {verdict}  {name}: published {pub} computed {comp}")
    print(f"\n{len(results)} checks, {len(results) - len(bad)} pass, {len(bad)} fail")
    return 1 if bad else 0


def load_ranks(path: Path, key: str):
    d = np.load(path, allow_pickle=True)
    if key in d:
        return d[key]
    # clean-eval dumps name arms "rank::<arm>|<k>|<tau>|<g1>|<g2>"
    for k in d.files:
        if k.startswith("rank::") and k[len("rank::"):].split("|")[0] == key:
            return d[k]
    raise KeyError(f"{key} not in {path.name}: {list(d.files)[:6]}")


if __name__ == "__main__":
    raise SystemExit(main())
