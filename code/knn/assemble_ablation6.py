#!/usr/bin/env python3
"""Assemble the six-combination x five-arm table from results/local/ablation6/*.json.

Columns per combo (all on TEST, same frozen checkpoint):
  Backbone       <combo>_test.json  base.all
  CP             cp_only_best.all          (cell (g1*, 0))
  DR             dr_only_best.all          (cell (0, g2*))
  CP+DR          picked.all
  Pure retrieval <combo>_knn_only.json  evidence_only[0].all
Deltas are against the backbone of the same checkpoint.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "results/local/ablation6"
COMBOS = [("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
          ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
          ("GDELT", "TeRDy"), ("GDELT", "TCompoundE")]


def load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pure_of(kn):
    if not kn:
        return None
    if "evidence_only" in kn and kn["evidence_only"]:
        return kn["evidence_only"][0]["all"]
    try:
        return kn["configs"][0]["grid"][0]["all"]
    except Exception:
        return None


rows = []
for ds, bb in COMBOS:
    tag = f"{ds}_{bb}"
    te = load(DIR / f"{tag}_test.json")
    kn = load(DIR / f"{tag}_knn_only.json")
    if te is None:
        rows.append({"tag": tag, "missing": "test.json"})
        continue
    base = te["base"]["all"]
    cp = (te.get("cp_only_best") or {}).get("all")
    dr = (te.get("dr_only_best") or {}).get("all")
    both = te["picked"]["all"]
    pure = pure_of(kn)
    best_single = max([x for x in (cp, dr, pure) if x is not None])
    rows.append({
        "tag": tag, "dataset": ds, "backbone": bb, "n_q": te.get("n_q"),
        "base": base, "cp": cp, "dr": dr, "both": both, "pure": pure,
        "g1": te["picked"]["g1"], "g2": te["picked"]["g2"],
        "cfg": te["picked"]["config"],
        "d_cp": None if cp is None else cp - base,
        "d_dr": None if dr is None else dr - base,
        "d_both": both - base,
        "d_pure": None if pure is None else pure - base,
        "best_single": best_single,
        "d_vs_best_single": both - best_single,
    })

print("| 组合 | n | Backbone | +CP | +DR | +CP+DR | 纯检索 | ΔCP | ΔDR | Δ(CP+DR) | 双源−最优单源 | (g1,g2) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for r in rows:
    if "missing" in r:
        print(f"| {r['tag']} | — | — | — | — | — | — | — | — | — | — | 缺 {r['missing']} |")
        continue
    f = lambda x: "—" if x is None else f"{x:.4f}"
    fd = lambda x: "—" if x is None else f"{x:+.4f}"

    def mark(x):
        return f"**{f(x)}**" if x is not None and x == r["both"] else f(x)

    print(f"| {r['tag']} | {r['n_q']} | {f(r['base'])} | {f(r['cp'])} | {f(r['dr'])} | "
          f"{mark(r['both'])} | {f(r['pure'])} | {fd(r['d_cp'])} | {fd(r['d_dr'])} | "
          f"{fd(r['d_both'])} | {fd(r['d_vs_best_single'])} | {r['g1']:g},{r['g2']:g} |")

out = ROOT / "results/local/ablation6/summary.json"
out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"\n[out] {out}")
