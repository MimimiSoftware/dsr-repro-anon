"""Extract complete float environments (table/table*) from a LaTeX source by label.

Used to port the nine review-response tables built in paper_20261116_r6.tex
into the v5/v7 layout without retyping them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = [
    "tab:tie",
    "tab:interp",
    "tab:mech",
    "tab:isolation",
    "tab:hkfull",
    "tab:timing",
    "tab:cpkernel",
    "tab:taudual",
    "tab:gdeltpub2",
]


def extract(text: str, label: str) -> str:
    pos = text.find("\\label{" + label + "}")
    if pos < 0:
        raise SystemExit(f"[abort] label {label} not found")
    # nearest \begin{table or \begin{table*} before the label
    starts = [
        (text.rfind("\\begin{table*}", 0, pos), "\\begin{table*}", "\\end{table*}"),
        (text.rfind("\\begin{table}", 0, pos), "\\begin{table}", "\\end{table}"),
    ]
    starts = [s for s in starts if s[0] >= 0]
    if not starts:
        raise SystemExit(f"[abort] no table float before {label}")
    begin, btok, etok = max(starts, key=lambda s: s[0])
    end = text.find(etok, begin)
    if end < 0:
        raise SystemExit(f"[abort] no {etok} after {label}")
    return text[begin:end + len(etok)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    text = args.tex.read_text(encoding="utf-8")
    got = {lab: extract(text, lab) for lab in LABELS}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(got, ensure_ascii=False, indent=1), encoding="utf-8")
    for lab, body in got.items():
        nrow = body.count("\\\\")
        print(f"[ok] {lab:16s} {len(body):6d} chars  ~{nrow:3d} rows")


if __name__ == "__main__":
    main()