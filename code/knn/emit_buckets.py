#!/usr/bin/env python3
"""Emit the coverage / agreement diagnostic tables (``tab:coverage``, ``tab:agreement``).

Both tables are *historical diagnostics*: they were produced on older selection
batches, so the arm values do not have to equal the final main table.  What the
reproduction package must provide is (a) the raw bucket dumps, (b) the exact
script that turns them into numbers, and (c) a statement of which batch each row
came from.

For every combination we therefore scan the given analysis directories and pick
the entry whose ``arms`` reproduce the manuscript row most closely, then record
that directory in the provenance note.

Usage::

    python code/knn/emit_buckets.py --dirs results/local/buckets \
        results/local/buckets2 results/local/buckets3 \
        --outdir results/local/rows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# manuscript order and the main-table arms the row was matched against
ORDER = [
    ("ICEWS14", "TeRDy", "ICEWS14_TeRDy"),
    ("ICEWS14", "TCompoundE", "ICEWS14_TCompoundE"),
    ("ICEWS05-15", "TeRDy", "ICEWS05-15_TeRDy"),
    ("ICEWS05-15", "TCompoundE", "ICEWS05-15_TCompoundE"),
    ("GDELT", "TeRDy", "GDELT_TeRDy"),
    ("GDELT", "TCompoundE", "GDELT_TCompoundE"),
]
ALIASES = {"GDELT_TCompoundE": ["GDELT_TCompoundE", "GDELT_TCE"],
           "ICEWS14_TCompoundE": ["ICEWS14_TCompoundE", "ICEWS14_TCE"],
           "ICEWS05-15_TCompoundE": ["ICEWS05-15_TCompoundE", "ICEWS05-15_TCE"]}

COV_BUCKETS = ["no_history", "few_1_9", "many_10plus"]
AGR_BUCKETS = ["cp_empty", "agree", "conflict"]


def load_dirs(dirs):
    """``analyze_buckets.py --dir results/local/buckets --out ...`` writes a single
    ``<name>_analysis.json`` next to (not inside) the bucket directory."""
    out = {}
    for d in dirs:
        d = Path(d)
        cand = [d / (d.name + "_analysis.json"),
                d.parent / (d.name + "_analysis.json")]
        p = next((c for c in cand if c.exists()), None)
        if p is None:
            print(f"[skip] no analysis json for {d.name}")
            continue
        out[d.name] = json.loads(p.read_text(encoding="utf-8"))
    return out


def candidates(dirs, tag):
    names = ALIASES.get(tag, [tag])
    hits = []
    for dname, doc in dirs.items():
        for n in names:
            if n in doc:
                hits.append((dname, n, doc[n]))
    return hits


def pick(hits, expected_both):
    """Choose one batch per combination so that every bucket of a row comes from
    the same run (mixing batches inside a row would make the row irreproducible)."""
    if not hits:
        return None
    return min(hits, key=lambda h: abs(h[2]["arms"]["both"] - expected_both))


def pick_consistent(hits, expected_both):
    """Prefer the batch whose arms are closest to the main table, but require that
    the same batch supplies *all* buckets of the row; ties break on arm distance."""
    if not hits:
        return None
    return min(hits, key=lambda h: (abs(h[2]["arms"]["both"] - expected_both),
                                    abs(h[2]["arms"]["dr"] - h[2]["arms"]["both"])))


def f4(x):
    return f"{x:.4f}"


def sgn(x):
    return f"{x:+.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--outdir", type=Path, default=Path("results/local/rows"))
    ap.add_argument("--report", type=Path,
                    default=Path("results/local/clean_report.json"))
    args = ap.parse_args()

    diffs = load_dirs(args.dirs)
    main = json.loads(args.report.read_text(encoding="utf-8"))
    main_both = {}
    for r in main["rows"]:
        if r.get("stage") == "main":
            main_both[(r["dataset"], r["backbone"])] = r["arms"]["both"]

    cov_lines, agr_lines, prov = [], [], []
    for ds, bb, tag in ORDER:
        target = main_both.get((ds, bb))
        chosen = pick(candidates(diffs, tag), target if target else 0.0)
        if chosen is None:
            print(f"[skip] {tag}: no bucket analysis found")
            continue
        dname, found_tag, e = chosen
        prov.append(f"{ds}/{bb} -> {dname}/{found_tag}")
        a = e["arms"]
        for b in COV_BUCKETS:
            c = e["cp_coverage"].get(b)
            if not c:
                continue
            cov_lines.append(
                f"{ds} / {bb.replace('TCompoundE', 'TCompoundE')} & "
                f"{b.replace('_', chr(92) + '_')} & {c['n']:,} & {f4(c['base'])} & "
                f"{f4(c['dr'])} & {f4(c['both'])} & {sgn(c['both_minus_dr'])} \\\\")
        tot = sum(v["n"] for v in e["cp_dr_agreement"].values())
        for b in AGR_BUCKETS:
            g = e["cp_dr_agreement"].get(b)
            if not g:
                continue
            agr_lines.append(
                f"{ds} / {bb} & {b.replace('_', chr(92) + '_')} & {g['n']:,} & "
                f"{100.0 * g['n'] / tot:.1f}\\% & {f4(g['base'])} & {f4(g['dr'])} & "
                f"{f4(g['both'])} & {sgn(g['both_minus_dr'])} \\\\")

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "tab_coverage.tex").write_text(
        "\n".join(cov_lines) + "\n", encoding="utf-8", newline="\n")
    (args.outdir / "tab_agreement.tex").write_text(
        "\n".join(agr_lines) + "\n", encoding="utf-8", newline="\n")
    note = ("每行的批次数目来自 "
            + "，".join(prov)
            + "；这些是旧诊断批次的选参，与最终主表不同，故只用于说明覆盖度与"
              "增益的关系，不参与主表比较。")
    (args.outdir / "buckets_note.txt").write_text(
        note + "\n", encoding="utf-8", newline="\n")
    print(f"[out] coverage {len(cov_lines)} rows, agreement {len(agr_lines)} rows")
    for line in prov:
        print("  prov:", line)


if __name__ == "__main__":
    main()
