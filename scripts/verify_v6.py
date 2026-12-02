"""Verification for the v6 build: tab:public last row is now the dual-source row.

Checks (all must pass, exit code 0):
  1. 14 data rows, 12 numeric cells each, in tab:public
  2. the last row's twelve values equal the dual-source three-seed means
  3. per-column top-three shading matches the recomputed ranking
  4. assets/literature_original_full.csv agrees with the tex
  5. no stale numbers (0.5381 / 0.6501 / 0.7025 / 0.8470 / 「DSR（本文，融合）」)
     remain anywhere in main.tex, except the explicitly-allowed 全量 table row
  6. the compiled PDF has 18 pages, zero errors, zero missing glyphs,
     and tab:public on page 6

Usage: python verify_v6.py [--tex PATH] [--pdf PATH] [--csv PATH]
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5"

EXPECT = [
    "0.5629", "0.4864", "0.5988", "0.7023",
    "0.6506", "0.5689", "0.7007", "0.8013",
    "0.7035", "0.6225", "0.7561", "0.8495",
]
COLORS = ["rankone", "ranktwo", "rankthree"]
# numbers that belong to the old DR-only batch and must not linger in prose
STALE = ["0.5381", "0.6501", "0.7025", "0.8470", "DSR（本文，融合）"]

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


def cells_of(line: str) -> list[str]:
    parts, buf, depth, i = [], [], 0, 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            buf.append(line[i:i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def number(cell: str) -> str | None:
    body = re.sub(r"\\cellcolor\{[^}]+\}", "", cell)
    body = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body)
    m = re.search(r"\d+\.\d+", body)
    return m.group(0) if m else None


def color(cell: str) -> str | None:
    m = re.search(r"\\cellcolor\{([^}]+)\}", cell)
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(SRC / "main_v6.tex"))
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--csv", default=str(SRC / "assets" / "literature_original_full.csv"))
    args = ap.parse_args()

    tex = Path(args.tex).read_text(encoding="utf-8")

    # --- 1/2: rows and last-row values ------------------------------------
    pos = tex.index("\\label{tab:public}")
    m = re.search(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", tex[pos:], re.S)
    check(m is not None, "tab:public tabular not found")
    block = m.group(0) if m else ""
    rows = [ln for ln in block.splitlines()
            if ln.count("&") == 12 and re.search(r"\d\.\d|—", ln)]
    check(len(rows) == 14, f"expected 14 data rows, got {len(rows)}")

    grid: list[list[Decimal | None]] = []
    for ln in rows:
        grid.append([Decimal(v) if (v := number(c)) else None for c in cells_of(ln)[1:]])
    check(all(len(r) == 12 for r in grid), "some row does not have 12 numeric cells")

    last = [number(c) for c in cells_of(rows[-1])[1:]]
    check(last == EXPECT, f"last row values mismatch: {last}")
    check("DSR（本文，双源）" in rows[-1], "last row label is not 双源")

    # --- 3: shading -------------------------------------------------------
    for col in range(12):
        colvals = [r[col] for r in grid if r[col] is not None]
        tops = sorted(set(colvals), reverse=True)[:3]
        for ri, ln in enumerate(rows):
            cell = cells_of(ln)[1 + col]
            got = color(cell)
            v = grid[ri][col]
            want = COLORS[tops.index(v)] if (v is not None and v in tops) else None
            check(got == want, f"shading row {ri} col {col}: got {got}, want {want}")

    # --- 4: csv -----------------------------------------------------------
    with Path(args.csv).open(encoding="utf-8-sig", newline="") as fh:
        raw = list(csv.DictReader(fh))
    data = raw[:-1]  # the trailing Pure-retrieval row is not in the tex table
    check(len(data) == 14, f"csv has {len(data)} data rows")
    csv_last = list(data[-1].values())[1:]
    check(csv_last == EXPECT, f"csv last row mismatch: {csv_last}")
    check(list(data[-1].values())[0] == "DSR（本文，双源）", "csv last row label")

    # --- 5: stale numbers --------------------------------------------------
    # Numbers like 0.702585 legitimately contain 0.7025 as a prefix, so the
    # scan must not match a longer decimal that merely starts with a stale one.
    for s in STALE:
        if s[0].isdigit():
            n = len(re.findall(re.escape(s) + r"(?!\d)", tex))
        else:
            n = tex.count(s)
        check(n == 0, f"stale {s} still present {n}x")
    check("0.538968" in tex, "the 全量 table row 0.538968 disappeared")
    check("0.702585" in tex, "the appendix gamma row 0.702585 disappeared")

    # --- 6: prose anchors --------------------------------------------------
    check("本文行为 CP 与 DR 双源三 seed 均值" in tex, "table note not updated")
    check("双源三 seed 均值 0.5629 高于纯检索 0.5544" in tex, "pure-retrieval sentence not updated")

    # --- 7: pdf -----------------------------------------------------------
    if args.pdf:
        pdf = Path(args.pdf)
        check(pdf.exists(), f"pdf missing: {pdf}")
        if pdf.exists():
            aux = pdf.with_suffix(".aux")
            if aux.exists():
                a = aux.read_text(encoding="utf-8", errors="ignore")
                mm = re.search(r"\\newlabel\{tab:public\}\{\{5\}\{(\d+)\}", a)
                check(mm is not None, "tab:public not in aux")
                if mm:
                    check(mm.group(1) == "6", f"tab:public on page {mm.group(1)}, expected 6")
            log = pdf.with_suffix(".log")
            if log.exists():
                lg = log.read_text(encoding="utf-8", errors="ignore")
                check(re.search(r"(?m)^! ", lg) is None, "LaTeX errors in log")
                check("Missing character" not in lg, "missing glyphs in log")
                pm = re.search(r"Output written on .*?\((\d+) pages", lg)
                check(pm is not None and pm.group(1) == "18",
                      f"page count {pm.group(1) if pm else '?'} != 18")

    if failures:
        print(f"FAIL ({len(failures)})")
        for f in failures:
            print("  -", f)
        return 1
    print("verify_v6: all checks passed (14 rows, 12 cols, shading, csv, no stale numbers)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
