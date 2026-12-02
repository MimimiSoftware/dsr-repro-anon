"""Aggregate the frequency-variant ablation over three seeds (table 11 in v5/v8).

For each combo/seed: pick g1 by VALID-1 MRR inside each variant, read that g1's
TEST dAll, then average across seeds (mean +- sample sd).
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FB = ROOT / "results" / "local" / "freqbase"

COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]
SEEDS = ["", "_s1", "_s2"]
VARIANTS = ["cp_default", "cp_flat", "cp_flat_beta", "cp_notime_bonus_off"]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def pick_and_test(ds: str, bb: str, suf: str, variant: str):
    vp = FB / f"{ds}_{bb}{suf}_valid.json"
    tp = FB / f"{ds}_{bb}{suf}_test.json"
    if not vp.exists() or not tp.exists():
        return None
    v = {x["name"]: x for x in load(vp)["variants"]}[variant]
    best = max(v["grid"], key=lambda c: c["v1"])
    g1 = best["g1"]
    t = {x["name"]: x for x in load(tp)["variants"]}[variant]
    cell = min(t["grid"], key=lambda c: abs(c["g1"] - g1))
    return g1, cell["dAll"], load(tp)["base"]["all"]


def main() -> None:
    out = {}
    for ds, bb in COMBOS:
        rows = {}
        for var in VARIANTS:
            ds_, g1s, bases = [], [], []
            for suf in SEEDS:
                r = pick_and_test(ds, bb, suf, var)
                if r is None:
                    print(f"[warn] missing freq for {ds}/{bb}{suf or '_s0'}")
                    continue
                g1, d, base = r
                g1s.append(g1)
                ds_.append(d)
                bases.append(base)
            if not ds_:
                continue
            rows[var] = {
                "n_seeds": len(ds_),
                "mean": st.mean(ds_),
                "sd": st.stdev(ds_) if len(ds_) > 1 else 0.0,
                "per_seed": ds_,
                "g1": g1s,
                "base_mean": st.mean(bases),
            }
        out[f"{ds}|{bb}"] = rows

    p = ROOT / "work" / "v8_freq.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    hdr = f"{'combo':28s} {'base':>7s} " + " ".join(f"{v:>22s}" for v in VARIANTS)
    print(hdr)
    for key, rows in out.items():
        base = next(iter(rows.values()))["base_mean"]
        cells = []
        for v in VARIANTS:
            r = rows[v]
            cells.append(f"{r['mean']:+.4f}±{r['sd']:.4f}      ")
        print(f"{key:28s} {base:7.4f} " + " ".join(cells))
    print(f"\n[out] {p}")


if __name__ == "__main__":
    main()