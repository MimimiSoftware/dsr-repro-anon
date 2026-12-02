"""Aggregate three-seed results for the v8 tables (no GPU needed).

Outputs work/v8_numbers.json consumed by patch_v8.py.

Sources
-------
results/local/clean/<ds>_<bb>[_s1|_s2]_test.json   per-seed five-arm results (seed0 has no suffix)
results/local/seen/<ds>_<bb>[_s1|_s2].json         per-seed seen/unseen split
results/local/clean_report.json                    paired statistics (stage None=seed0, 'seed'=s1/s2)
results/local/dclean_full/*.json                   D-clean full-scale five-arm
results/local/freqbase/*.json                      frequency-variant ablation
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "results" / "local"

COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]
SEEDS = ["", "_s1", "_s2"]
ARMS = ["base", "cp", "dr", "both", "pure"]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def seed_file(ds: str, bb: str, suf: str, split: str = "test") -> Path:
    return LOCAL / "clean" / f"{ds}_{bb}{suf}_{split}.json"


def arm_values(js) -> dict:
    picks = js["picks"]
    out = {"base": js["base"]["all"]}
    for a in ("cp", "dr", "both", "pure"):
        out[a] = picks[a]["all"]
    return out


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], 0.0
    return st.mean(xs), st.stdev(xs)


def build_five_arm():
    rows = []
    for ds, bb in COMBOS:
        per = []
        for suf in SEEDS:
            p = seed_file(ds, bb, suf)
            if not p.exists():
                print(f"[warn] missing {p}")
                continue
            v = arm_values(load(p))
            v["delta"] = v["both"] - max(v["base"], v["cp"], v["dr"], v["pure"])
            v["_suf"] = suf or "_s0"
            v["_picks"] = load(p)["picks"]
            per.append(v)
        if not per:
            continue
        agg = {}
        for k in ARMS + ["delta"]:
            m, s = mean_sd([x[k] for x in per])
            agg[k] = (m, s)
        rows.append({"dataset": ds, "backbone": bb, "n_seeds": len(per),
                     "agg": agg,
                     "per_seed": [{k: v[k] for k in ARMS + ["delta", "_suf", "_picks"]} for v in per]})
    return rows


def build_seen():
    """seen/unseen split per seed.

    File naming uses an explicit ``_s0/_s1/_s2`` suffix everywhere; the JSON
    layout is ``{"groups": [{name, n, baseline, treatment, delta, share_of_total_delta}]}``.
    """
    rows = []
    for ds, bb in COMBOS:
        per = []
        for i, suf in enumerate(SEEDS):
            tag = suf if suf else "_s0"
            p = LOCAL / "seen" / f"{ds}_{bb}{tag}.json"
            if not p.exists():
                print(f"[warn] missing {p}")
                continue
            per.append(load(p))
        if not per:
            continue

        def series(name: str, field: str):
            out = []
            for js in per:
                idx = {g["name"]: g for g in js["groups"]}
                if name not in idx:
                    raise SystemExit(f"[abort] group {name} missing in {ds}_{bb}")
                out.append(idx[name][field])
            return out

        rows.append({
            "dataset": ds, "backbone": bb, "n_seeds": len(per),
            "seen_n": series("seen_srt_gold_not_in_train", "n")[0],
            "unseen_n": series("unseen_srt", "n")[0],
            "seen_delta": series("seen_srt_gold_not_in_train", "delta"),
            "unseen_delta": series("unseen_srt", "delta"),
            "unseen_share": series("unseen_srt", "share_of_total_delta"),
        })
    return rows


def build_paired():
    js = load(LOCAL / "clean_report.json")
    paired = js["paired"]
    pairs = sorted({(x["a"], x["b"]) for x in paired})
    return {"pairs": [list(p) for p in pairs], "rows": paired}


def build_paired_by_combo():
    """Per-combo per-seed paired rows for both-vs-reference.

    ``clean_report.json`` stores main (seed0, ``stage=None``) and seed1/2
    (``stage='seed'``) rows; distinguish them by order of appearance because
    the seed rows carry no seed index.  Reference arm is DR for ICEWS and pure
    retrieval for GDELT (the VALID-1 best single source).
    """
    js = load(LOCAL / "clean_report.json")
    ref = {("ICEWS14", "TeRDy"): "dr", ("ICEWS14", "TCompoundE"): "dr",
           ("ICEWS05-15", "TeRDy"): "dr", ("ICEWS05-15", "TCompoundE"): "dr",
           ("GDELT", "TeRDy"): "pure", ("GDELT", "TCompoundE"): "pure"}
    out = []
    for ds, bb in COMBOS:
        rows = [x for x in js["paired"]
                if x["dataset"] == ds and x["backbone"] == bb
                and x["a"] == "both" and x["b"] == ref[(ds, bb)]]
        if not rows:
            print(f"[warn] no paired both/{ref[(ds, bb)]} for {ds}/{bb}")
            continue
        out.append({
            "dataset": ds, "backbone": bb, "ref": ref[(ds, bb)],
            "per_seed": [{
                "stage": r.get("stage"),
                "delta": r["delta"], "ci95": r["bootstrap"]["ci95"],
                "p_positive": r["bootstrap"]["p_positive"],
                "improved": r["improved"], "degraded": r["degraded"],
                "unchanged": r["unchanged"],
                "mean_rank_a": r["mean_rank_a"], "mean_rank_b": r["mean_rank_b"],
            } for r in rows],
        })
    return out


def _dclean_one(tag: str, suf: str):
    """One file set: dclean_full/<tag><suf>_test.json (+ _pure)."""
    tv = LOCAL / "dclean_full" / f"{tag}{suf}_test.json"
    pv = LOCAL / "dclean_full" / f"{tag}{suf}_test_pure.json"
    if not tv.exists():
        return None
    js = load(tv)
    picks = js["picks"]
    pure = load(pv)["evidence_only"][0]["all"] if pv.exists() else None
    rec = {
        "n_q": js["n_q"],
        "base": js["base"]["all"],
        "cp": picks["cp"]["all"], "cp_cfg": picks["cp"],
        "dr": picks["dr"]["all"], "dr_cfg": picks["dr"],
        "both": picks["both"]["all"], "both_cfg": picks["both"],
        "pure": pure,
    }
    best = max(rec["base"], rec["cp"], rec["dr"], rec["pure"] or 0.0)
    rec["delta"] = rec["both"] - best
    return rec


def build_dclean_full():
    """Aggregate every available seed of the D-clean full-scale five-arm run."""
    out = []
    for tag, bb in (("TeRDy", "TeRDy"), ("TCE", "TCompoundE")):
        per = []
        for suf in ("", "_s1", "_s2"):
            r = _dclean_one(tag, suf)
            if r is not None:
                per.append({"seed": suf or "_s0", **r})
        if not per:
            print(f"[warn] no dclean_full files for {tag}")
            continue
        rec = {"backbone": bb, "n_q": per[0]["n_q"], "n_seeds": len(per), "per_seed": per}
        for a in ("base", "cp", "dr", "both", "pure", "delta"):
            m, sd = mean_sd([x[a] for x in per])
            rec[a] = m
            rec[a + "_sd"] = sd
        rec["cp_cfgs"] = [(x["cp_cfg"]["k"], x["cp_cfg"]["tau"], x["cp_cfg"]["g1"]) for x in per]
        rec["both_cfgs"] = [(x["both_cfg"]["k"], x["both_cfg"]["tau"], x["both_cfg"]["g1"], x["both_cfg"]["g2"]) for x in per]
        out.append(rec)
    return out


def main():
    nums = {
        "five_arm": build_five_arm(),
        "seen": build_seen(),
        "paired": build_paired(),
        "paired_by_combo": build_paired_by_combo(),
        "dclean_full": build_dclean_full(),
    }
    out = ROOT / "work" / "v8_numbers.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nums, ensure_ascii=False, indent=1), encoding="utf-8")

    print("== five arm (3 seeds) ==")
    for r in nums["five_arm"]:
        a = r["agg"]
        print(f"{r['dataset']:11s}/{r['backbone']:12s} n_seeds={r['n_seeds']} "
              f"base {a['base'][0]:.4f}±{a['base'][1]:.4f} "
              f"cp {a['cp'][0]:.4f}±{a['cp'][1]:.4f} "
              f"dr {a['dr'][0]:.4f}±{a['dr'][1]:.4f} "
              f"both {a['both'][0]:.4f}±{a['both'][1]:.4f} "
              f"pure {a['pure'][0]:.4f}±{a['pure'][1]:.4f} "
              f"d {a['delta'][0]:+.6f}±{a['delta'][1]:.6f}")
    print("== seen (3 seeds) ==")
    for r in nums["seen"]:
        print(f"{r['dataset']:11s}/{r['backbone']:12s} seen n={r['seen_n']} "
              f"d={['%+.5f' % x for x in r['seen_delta']]} unseen n={r['unseen_n']} "
              f"d={['%+.5f' % x for x in r['unseen_delta']]} "
              f"share={['%.1f' % (100 * x) for x in r['unseen_share']]}")
    print("== dclean full ==")
    for r in nums["dclean_full"]:
        print(f"{r['backbone']:12s} n={r['n_q']} base {r['base']:.4f} cp {r['cp']:.4f} "
              f"dr {r['dr']:.4f} both {r['both']:.4f} pure {r['pure']} d {r['delta']:+.6f}")
    print("== paired pairs ==")
    print(nums["paired"]["pairs"])
    print(f"\n[out] {out}")


if __name__ == "__main__":
    main()