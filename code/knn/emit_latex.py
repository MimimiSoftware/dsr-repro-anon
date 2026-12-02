"""Turn ``clean_report.json`` into LaTeX rows for the paper.

Emits three snippets the patcher can splice in verbatim:

* ``tab_clean.tex``   -- the six-row five-column main table body
* ``tab_paired.tex``  -- paired TEST statistics (both vs backbone, both vs best single)
* ``tab_seedarms.tex`` -- GDELT three seeds with independently selected arms

Usage:
    python emit_latex.py --report results/local/clean_report.json --outdir work/latex
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

DS_ORDER = {"ICEWS14": 0, "ICEWS05-15": 1, "GDELT": 2}
BB_ORDER = {"TeRDy": 0, "TCompoundE": 1}
BB_TEX = {"TeRDy": "TeRDy", "TCompoundE": "TCompoundE"}
DS_TEX = {"ICEWS14": "ICEWS14", "ICEWS05-15": "ICEWS05-15", "GDELT": "GDELT"}
ARM_TEX = {"cp": "CP", "dr": "DR", "both": "CP+DR", "pure": "Pure"}


def f4(x: float) -> str:
    return f"{x:.4f}"


def f6s(x: float) -> str:
    return f"{x:+.6f}"


def ci_tex(b: dict | None) -> str:
    if not b:
        return "--"
    lo, hi = b["ci95"]
    return f"[{lo:+.6f}, {hi:+.6f}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=Path("results/local/clean_report.json"))
    ap.add_argument("--outdir", type=Path, default=Path("work/latex"))
    args = ap.parse_args(argv)

    rep = json.loads(args.report.read_text(encoding="utf-8"))
    all_rows = rep["rows"]
    rows = sorted([r for r in all_rows if r.get("stage", "main") == "main"],
                  key=lambda r: (DS_ORDER.get(r["dataset"], 9),
                                 BB_ORDER.get(r["backbone"], 9)))
    args.outdir.mkdir(parents=True, exist_ok=True)

    # ---- main table ------------------------------------------------------- #
    lines = []
    for r in rows:
        a = r["arms"]
        dv = r.get("delta_single")
        dvs = f"{dv:+.6f}" if dv is not None else "--"
        lines.append(
            f"{DS_TEX[r['dataset']]} / {BB_TEX[r['backbone']]} & 0 / 1 & "
            f"{r['n_q']:,} & {f4(r['base'])} & {f4(a['cp'])} & {f4(a['dr'])} & "
            f"{f4(a['both'])} & {f4(a['pure'])} & {dvs} \\\\")
    (args.outdir / "tab_clean.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- paired table ----------------------------------------------------- #
    # Column layout must match the manuscript's existing tab:alignedci header
    # (组合 & 双源减 & 主表差值 & 95% CI & 状态), otherwise the spliced rows
    # would silently disagree with the table head.
    ARM_COL = {"cp": "CP", "dr": "DR", "pure": "PURE"}
    pl, seen = [], set()
    for r in rep["paired"]:
        if r["a"] != "both" or r["b"] not in ARM_COL:
            continue
        key = (r["dataset"], r["backbone"], r["b"])
        if key in seen:
            continue
        seen.add(key)
        pl.append(f"{DS_TEX[r['dataset']]} / {BB_TEX[r['backbone']]} & "
                  f"{ARM_COL[r['b']]} & {f6s(r['delta'])} & "
                  f"{ci_tex(r.get('bootstrap'))} & 已对齐 \\\\")
    (args.outdir / "tab_paired.tex").write_text("\n".join(pl) + "\n", encoding="utf-8")

    # ---- ranked-seed table (GDELT only, if present) ----------------------- #
    # tab:seedarms is a GDELT-specific table in the manuscript (its caption says
    # "GDELT 固定 D-clean 子样本"), so ICEWS seed rows must not be spliced into
    # it; they go to tab:seedicews below.
    seeds_all = sorted([r for r in all_rows if r.get("stage") == "seed"],
                       key=lambda r: (DS_ORDER.get(r["dataset"], 9),
                                      BB_ORDER.get(r["backbone"], 9),
                                      int(r.get("seed", 0))))
    seeds = [r for r in seeds_all if r["dataset"] == "GDELT"]
    sl = []
    prev = None
    for r in seeds:
        a = r["arms"]
        bbname = BB_TEX[r["backbone"]] if r["backbone"] != prev else ""
        prev = r["backbone"]
        # The manuscript's tab:seedarms has nine columns:
        # 骨干 & seed & Backbone & CP & DR & Pure & 双源 & Δ_single & Δ_backbone
        # so dataset and n_q must not be emitted here.
        dv = r.get("delta_single")
        dvs = f"{dv:+.6f}" if dv is not None else "--"
        sl.append(f"{bbname} & {r.get('seed', 0)} & {f4(r['base'])} & "
                  f"{f4(a['cp'])} & {f4(a['dr'])} & {f4(a['pure'])} & "
                  f"{f4(a['both'])} & {dvs} & "
                  f"{f6s(a['both'] - r['base'])} \\\\")
    (args.outdir / "tab_seedarms.tex").write_text("\n".join(sl) + "\n", encoding="utf-8")

    # ---- ICEWS per-seed five-arm table (E1) -------------------------------- #
    # The reviewer asked whether the ICEWS conclusions survive across seeds.
    # seed0 is the main-table row (same frozen picks), seeds 1 and 2 are the E1
    # runs, so the three seeds are directly comparable within one backbone.
    il = []
    icews0 = [r for r in rows if r["dataset"] != "GDELT"]
    for r in icews0:
        a = r["arms"]
        dv = r.get("delta_single")
        dvs = f"{dv:+.6f}" if dv is not None else "--"
        il.append(f"{DS_TEX[r['dataset']]} & {BB_TEX[r['backbone']]} & 0 & "
                  f"{f4(r['base'])} & {f4(a['cp'])} & {f4(a['dr'])} & "
                  f"{f4(a['pure'])} & {f4(a['both'])} & {dvs} & "
                  f"{f6s(a['both'] - r['base'])} \\\\")
    for r in seeds_all:
        if r["dataset"] == "GDELT":
            continue
        a = r["arms"]
        dv = r.get("delta_single")
        dvs = f"{dv:+.6f}" if dv is not None else "--"
        il.append(f"{DS_TEX[r['dataset']]} & {BB_TEX[r['backbone']]} & "
                  f"{r.get('seed', 0)} & {f4(r['base'])} & {f4(a['cp'])} & "
                  f"{f4(a['dr'])} & {f4(a['pure'])} & {f4(a['both'])} & "
                  f"{dvs} & {f6s(a['both'] - r['base'])} \\\\")
    (args.outdir / "tab_seedicews.tex").write_text("\n".join(il) + "\n",
                                                   encoding="utf-8")

    # Group means for the ICEWS seed runs: the prose sentence that used to say
    # "ICEWS 种子方差尚未测量" is now a measurement, so it must be generated
    # from the same JSON that produced the table.
    note, gain = [], []
    # GDELT's stage=seed rows also carry seed 0, which duplicates the main-table
    # row; dedupe by (dataset, backbone, seed) before aggregating, otherwise the
    # GDELT groups report four seeds instead of three.
    uniq = {}
    for r in all_rows:
        if r.get("delta_single") is None:
            continue
        key = (r["dataset"], r["backbone"], int(r.get("seed", 0)))
        prev = uniq.get(key)
        if prev is None or r.get("stage", "main") == "main":
            uniq[key] = r
    fam = list(uniq.values())
    for ds in ("ICEWS14", "ICEWS05-15", "GDELT"):
        for bb in ("TeRDy", "TCompoundE"):
            grp = [r for r in fam
                   if r["dataset"] == ds and r["backbone"] == bb]
            if len(grp) < 2:
                continue
            dsig = [r["delta_single"] for r in grp]
            dbk = [r["arms"]["both"] - r["base"] for r in grp]
            m = statistics.mean(dsig)
            sd = statistics.stdev(dsig) if len(dsig) > 1 else 0.0
            m2 = statistics.mean(dbk)
            sd2 = statistics.stdev(dbk) if len(dbk) > 1 else 0.0
            # number of seeds whose sign matches the group mean: the prose that
            # claims "all three point estimates share a sign" must be generated
            # from this count rather than asserted
            same = sum(1 for v in dsig if (v > 0) == (m > 0))
            if ds != "GDELT":
                note.append(f"{ds}/{bb} & {len(grp)} & {same} & "
                            f"{m:+.6f} & {sd:.6f} & {m2:+.6f} & {sd2:.6f}")
            # main-text three-seed summary: one row per combination, all three
            # datasets, so the stability evidence is visible before the appendix
            lo = min(dsig)
            hi = max(dsig)
            gain.append(f"{DS_TEX[ds]} / {BB_TEX[bb]} & {len(grp)} & {same}/{len(grp)} & "
                        f"{m:+.6f} & {sd:.6f} & {f6s(lo)} & {f6s(hi)} & "
                        f"{m2:+.6f} & {sd2:.6f} \\\\")
    (args.outdir / "tab_seedicews_note.tex").write_text("\n".join(note) + "\n",
                                                        encoding="utf-8")
    (args.outdir / "tab_seedgain.tex").write_text("\n".join(gain) + "\n",
                                                  encoding="utf-8")
    # how many of the seed runs (one per combination per seed) have a positive
    # point estimate: the prose must quote this count, not a constant
    n_pos = sum(1 for r in fam if r["delta_single"] > 0)
    (args.outdir / "seedgain_note.txt").write_text(
        f"{len(fam)} {n_pos}\n", encoding="utf-8")

    # ---- rank-change table ------------------------------------------------ #
    # For every combo, compare the fused ranking against the strongest single
    # source of *that* combo (the same baseline the main table's last column
    # uses), so all five rows come from one ordered export.
    rl = []
    for r in rows:
        if not r.get("paired_by_arm"):
            continue
        a = r["arms"]
        # The strong single source is the one selected on VALID-1; picking it
        # by TEST MRR would repeat the leak the reviewer flagged (P0-1).
        base_arm = r.get("best_single_valid") or max(
            ("cp", "dr", "pure"), key=lambda k: a.get(k, -1.0))
        st = r["paired_by_arm"].get(f"both_vs_{base_arm}")
        if not st:
            continue
        rl.append(f"{DS_TEX[r['dataset']]} / {BB_TEX[r['backbone']]} & "
                  f"{ARM_TEX[base_arm]} & {r['n_q']:,} & "
                  f"{st['improved']:,} & {st['degraded']:,} & "
                  f"{st['unchanged']:,} \\\\")
    (args.outdir / "tab_rankchanges.tex").write_text("\n".join(rl) + "\n",
                                                     encoding="utf-8")

    # ---- final-config table (tab:finalconfig) ----------------------------- #
    # Reviewer (2026-11-12): this table must be a straight function of the
    # frozen VALID picks, so that a reader can check table 4 against the main
    # table row by row.  It used to carry the old joint-grid marginal picks.
    fl = []
    for r in rows:
        p = r.get("picks_valid") or {}
        cp, dr, both = p.get("cp"), p.get("dr"), p.get("both")
        if not (cp and dr and both):
            continue
        cells = [
            f"{DS_TEX[r['dataset']]} / {BB_TEX[r['backbone']]}",
            f"{cp['g1']:g}", f"{int(dr['k'])}", f"{dr['tau']:g}",
            f"{dr['g2']:g}", f"{int(both['k'])}", f"{both['tau']:g}",
            f"{both['g1']:g}", f"{both['g2']:g}",
            ARM_TEX.get(r.get("best_single_valid"), "--"),
        ]
        fl.append(" & ".join(cells) + r" \\")
    (args.outdir / "tab_finalconfig.tex").write_text(
        "\n".join(fl) + "\n", encoding="utf-8")
    print(f"[out] {args.outdir/'tab_finalconfig.tex'} ({len(fl)} rows)")

    print(f"[out] {args.outdir/'tab_clean.tex'} ({len(lines)} rows)")
    print(f"[out] {args.outdir/'tab_paired.tex'} ({len(pl)} rows)")
    print(f"[out] {args.outdir/'tab_seedarms.tex'} ({len(sl)} rows)")
    print(f"[out] {args.outdir/'tab_seedicews.tex'} ({len(il)} rows)")
    print(f"[out] {args.outdir/'tab_rankchanges.tex'} ({len(rl)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
