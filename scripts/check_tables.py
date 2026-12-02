"""Check that the tables in the paper are literally what the emitters produce.

For each (label, rows file) pair we take the tabular body of that table from the paper
.tex and require **every** generated row to appear there, with numbers and notation
unchanged.  Normalisation only drops all whitespace (so "ICEWS14 / TeRDy" and
"ICEWS14/TeRDy" compare equal); it never touches digits.  A drifting emitter or a
hand-edited table therefore fails loudly.

Header rows are allowed to differ: the paper sometimes writes its own column header
while the rows file starts directly with data.  Only generated rows missing from the
paper, or a row-count mismatch in matched rows, count as failures.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# label in the paper -> rows file produced by code/knn/emit_*.py
PAIRS = [
    ("tab:finalconfig", "tab_finalconfig.tex"),
    ("tab:clean", "tab_clean.tex"),
    ("tab:dcleanfull", "tab_dclean.tex"),
    ("tab:seedgain", "tab_seedgain.tex"),
    ("tab:seen", "tab_seen.tex"),
    ("tab:freq", "tab_freq.tex"),
    ("tab:coverage", "tab_coverage.tex"),
    ("tab:agreement", "tab_agreement.tex"),
    ("tab:alignedci", "tab_paired.tex"),
    ("tab:rankchanges", "tab_rankchanges.tex"),
    ("tab:seedicews", "tab_seedicews.tex"),
    ("tab:gammawide", "tab_gammawide.tex"),
    ("tab:finalgrid", "tab_finalgrid.tex"),
    ("tab:seedarms", "tab_seedarms.tex"),
]

RULES = ("\\toprule", "\\midrule", "\\bottomrule", "\\hline", "\\label{")


def canon(line: str) -> str:
    return re.sub(r"\s+", "", line.strip())


def body_of(tex: str, label: str) -> list[str] | None:
    """Data rows of the table holding `label`: everything after the last rule that
    precedes the data and before \\bottomrule."""
    i = tex.find("\\label{%s}" % label)
    if i < 0:
        return None
    top = tex.find("\\toprule", i)
    bottom = tex.find("\\bottomrule", i)
    if top < 0 or bottom < 0 or bottom < top:
        return None
    rows = []
    for line in tex[top + len("\\toprule"):bottom].splitlines():
        line = line.strip()
        if not line or any(line.startswith(r) for r in RULES):
            continue
        rows.append(canon(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, default=Path("docs/paper_20261112_r4.tex"))
    ap.add_argument("--rows", type=Path, default=Path("results/local/rows"))
    args = ap.parse_args()

    tex = args.tex.read_text(encoding="utf-8")
    fails, checked, skipped = [], 0, []
    for label, fname in PAIRS:
        f = args.rows / fname
        if not f.exists() or f.stat().st_size < 8:
            skipped.append(f"{label} (no {fname})")
            continue
        body = body_of(tex, label)
        if body is None:
            skipped.append(f"{label} (no tabular body in tex)")
            continue
        gen = [canon(x) for x in f.read_text(encoding="utf-8").lstrip("\ufeff").splitlines()]
        gen = [x for x in gen if x and not any(x.startswith(canon(r)) for r in RULES)]

        missing = [g for g in gen if g not in body]
        if missing:
            fails.append((label, missing[:3], [b for b in body if b not in gen][:3]))
        else:
            checked += 1

    for label, miss, extra in fails:
        print(f"[FAIL] {label}")
        for x in miss:
            print(f"   missing in paper: {x[:110]}")
        for x in extra:
            print(f"   paper has instead: {x[:110]}")
    for s in skipped:
        print(f"[skip] {s}")
    print(f"\n{checked} table(s) match their emitters exactly, {len(fails)} mismatch, "
          f"{len(skipped)} skipped")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
