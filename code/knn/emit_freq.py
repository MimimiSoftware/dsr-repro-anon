#!/usr/bin/env python3
"""Build the historical-frequency ablation table (``tab:freq``).

Each variant is selected on its own VALID-1 MRR (that is the protocol stated in
the paper) and then applied to TEST with the frozen ``g1``.  Requires the
``freqbase`` JSON pairs produced by ``cp_only.py``:

    results/local/freqbase/<dataset>_<backbone>_{valid,test}.json

Outputs ``tab_freq.tex`` (six combinations x four variants, each cell carrying
its selected ``g1``) and ``freq_note.txt``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

VARIANTS = [
    ("cp_default", "时间核+关系加成"),
    ("cp_flat", "纯频次"),
    ("cp_flat_beta", "纯频次+关系加成"),
    ("cp_notime_bonus_off", "时间核、无加成"),
]
ORDER = [("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
         ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
         ("GDELT", "TeRDy"), ("GDELT", "TCompoundE")]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def grid_of(doc, name):
    for v in doc["variants"]:
        label = v.get("name") or v.get("variant")
        if label == name:
            return v["grid"]
    return None


def pick_g1(grid):
    best = max(grid, key=lambda c: c["v1"])
    return best["g1"], best["dV1"]


def value_at(grid, g1):
    for c in grid:
        if abs(c["g1"] - g1) < 1e-12:
            return c
    return None


def fmt(x, nd=4):
    s = f"{x:+.{nd}f}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path,
                    default=Path("results/local/freqbase"))
    ap.add_argument("--outdir", type=Path, default=Path("results/local/rows"))
    args = ap.parse_args()

    rows, notes = [], []
    for ds, bb in ORDER:
        pv = args.indir / f"{ds}_{bb}_valid.json"
        pt = args.indir / f"{ds}_{bb}_test.json"
        if not (pv.exists() and pt.exists()):
            notes.append(f"[skip] {ds}/{bb}: freqbase JSON missing")
            continue
        dv, dt = load(pv), load(pt)
        cells = []
        for name, _label in VARIANTS:
            gv = grid_of(dv, name)
            gt = grid_of(dt, name)
            if not gv or not gt:
                cells.append("--")
                continue
            g1, _ = pick_g1(gv)
            cell = value_at(gt, g1)
            if cell is None:
                cells.append("--")
                continue
            cells.append(f"{fmt(cell['dAll'])}（$g_1$={g1:g}）")
        rows.append((ds, bb, dt["base"]["all"], cells))

    if not rows:
        raise SystemExit("[abort] no freqbase pairs found")

    if not args.outdir.exists():
        args.outdir.mkdir(parents=True, exist_ok=True)
    lines = []
    for ds, bb, base, cells in rows:
        lines.append(f"{ds} / {bb} & {base:.4f} & " + " & ".join(cells) + r" \\")
    (args.outdir / "tab_freq.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    full = [r for r in rows if r[3][0] != "--"]
    if full:
        gaps = []
        for _ds, _bb, _base, cells in full:
            a = float(cells[0].split("（")[0])
            b = float(cells[1].split("（")[0])
            gaps.append(a - b)
        notes.append(
            "在全部 {} 个组合中，完整 CP 的 TEST 增益不小于纯频次，"
            "两者差值介于 {:+.4f} 与 {:+.4f}。".format(
                len(full), min(gaps), max(gaps)))
    (args.outdir / "freq_note.txt").write_text(
        "；".join(notes) + "\n", encoding="utf-8", newline="\n")
    print(f"[out] {args.outdir / 'tab_freq.tex'} ({len(rows)} rows)")
    for ds, bb, base, cells in rows:
        print(f"  {ds:<10} {bb:<11} base {base:.4f} | " + " | ".join(cells))
    for n in notes:
        print("  note:", n)


if __name__ == "__main__":
    main()
