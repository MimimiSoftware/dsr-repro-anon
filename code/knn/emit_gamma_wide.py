"""Emit the widened-gamma table (E2) that answers the reviewer's question.

The reviewer noted that the "检索通道顶在搜索网格上界" claim cannot be settled by
a grid whose upper bound is itself the selected value.  E2 re-runs the two GDELT
combos on a grid that extends well past the old bound (g_DR up to 320, g_CP up to
80).  This script turns those VALID JSON files into

* ``rows/tab_gammawide.tex`` -- DR-only VALID MRR at the widened strengths, one
  row per backbone, so the reader can see whether the curve is still rising at
  the old bound and where it actually peaks;
* ``rows/gamma_wide_note.txt`` -- a one-sentence summary naming the selected
  strength and whether it is interior or still on the new boundary.

Usage:
    python emit_gamma_wide.py --e2 results/local/clean_e2 --outdir results/local/rows
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# strengths printed in the table; must be a subset of the E2 grid
SHOW = [10.0, 40.0, 80.0, 160.0, 320.0]
OLD_BOUND = 40.0


def f4(x: float) -> str:
    return f"{x:.4f}"


def load(d: Path, bb: str):
    p = d / f"GDELT_{bb}_valid.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2", type=Path, default=Path("results/local/clean_e2"))
    ap.add_argument("--outdir", type=Path, default=Path("results/local/rows"))
    args = ap.parse_args(argv)

    rows, notes = [], []
    for bb in ("TeRDy", "TCompoundE"):
        d = load(args.e2, bb)
        if d is None:
            print(f"[skip] {bb}: {args.e2}/GDELT_{bb}_valid.json missing")
            continue
        picks = d["picks"]
        pdr = picks["dr"]
        # the DR curve for the (k, tau) the picker actually chose
        curve = {}
        for cell in d["arms"]["dr"]:
            if int(cell["k"]) != int(pdr["k"]) or abs(cell["tau"] - pdr["tau"]) > 1e-12:
                continue
            curve[round(float(cell["g2"]), 6)] = float(cell["v1"])
        if not curve:
            print(f"[skip] {bb}: no DR cells for k={pdr['k']} tau={pdr['tau']}")
            continue
        cells = [f"GDELT / {bb}", f"{int(pdr['k'])}", f"{pdr['tau']:g}"]
        for g in SHOW:
            v = curve.get(round(g, 6))
            cells.append(f4(v) if v is not None else "--")
        gmax = max(curve, key=lambda g: curve[g])
        cells.append(f"{gmax:g}")
        rows.append(" & ".join(cells) + r" \\")

        # "still on the boundary" means the argmax sits at the largest strength
        # actually evaluated -- not merely that it equals itself
        at_bound = gmax >= max(curve) - 1e-9
        where = "仍落在新网格上界" if at_bound else "落在新网格内部"
        notes.append(
            f"{bb} 的 DR 单源在扩展网格上于 $g_{{DR}}={gmax:g}$ 取得最高验证 MRR"
            f"（{curve[gmax]:.4f}），{where}；旧上界 40 处为 {curve.get(40.0, float('nan')):.4f}。")

    if not rows:
        print("[abort] no E2 output found; nothing emitted")
        return 1

    args.outdir.mkdir(parents=True, exist_ok=True)
    head = ("骨干 & $K$ & $\\tau$ & " + " & ".join(f"$g_{{DR}}$={g:g}" for g in SHOW)
            + " & 选定 $g_{DR}$ \\\\")
    (args.outdir / "tab_gammawide.tex").write_text(head + "\n" + "\n".join(rows) + "\n",
                                                  encoding="utf-8")
    (args.outdir / "gamma_wide_note.txt").write_text(" ".join(notes) + "\n",
                                                     encoding="utf-8")
    print(f"[out] {args.outdir/'tab_gammawide.tex'} ({len(rows)} rows)")
    print(" ".join(notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
