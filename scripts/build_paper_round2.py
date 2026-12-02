"""One-shot rebuild of the revised manuscript (round 2).

Every number in the paper must be regenerated from the result JSON, never typed
by hand.  This driver runs the whole chain in the only order that is safe:

    clean_report.py  -> emit_latex.py / emit_gamma_wide.py  (rows/*.tex)
    source tex -> paper_work.tex -> patch_paper.py -> patch_round2.py
    xelatex twice -> page / error counts

Patching is always applied to a *fresh* copy of the source manuscript: the
previous revision is itself a patched file, and re-patching it makes the
anchors ambiguous (`[abort] export paragraph anchor not unique`).

Usage
    python scripts/build_paper_round2.py                 # full run
    python scripts/build_paper_round2.py --skip-report   # reuse existing rows
    python scripts/build_paper_round2.py --no-compile
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC_TEX = Path(r"C:\Users\Anonymous\Documents\Codex\2026-11-10\ba\outputs"
               r"\DSR_含预备知识_审稿意见复核修订稿_20261111.tex")
OUT_DIR = Path(r"C:\Users\Anonymous\Documents\Codex\2026-11-10\ba\outputs")
OUT_NAME = "DSR_含预备知识_种子方差与网格上探修订稿_20261112.tex"
WORK = REPO / "results" / "local" / "paper_work.tex"
ASSETS = OUT_DIR / "assets"


def run(cmd: list[str], **kw) -> int:
    print("[run]", " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, **kw)
    return p.returncode


def py(*args) -> int:
    return run([sys.executable, *[str(a) for a in args]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-report", action="store_true",
                    help="reuse results/local/clean_report.json and rows/*.tex")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--overlay", type=Path,
                    default=REPO / "results" / "local" / "clean_e2")
    args = ap.parse_args(argv)

    rows = REPO / "results" / "local" / "rows"
    rows.mkdir(parents=True, exist_ok=True)

    if not args.skip_report:
        cmd = [REPO / "code" / "knn" / "clean_report.py",
               "--boot", str(args.boot), "--seed", str(args.seed)]
        if args.overlay.exists():
            cmd += ["--overlay", str(args.overlay)]
        else:
            print(f"[note] overlay {args.overlay} absent; using seed0 grid only")
        if py(*cmd) != 0:
            return 1
        if py(REPO / "code" / "knn" / "emit_latex.py",
              "--report", REPO / "results" / "local" / "clean_report.json",
              "--outdir", rows) != 0:
            return 1
        py(REPO / "code" / "knn" / "emit_gamma_wide.py",
           "--e2", args.overlay, "--outdir", rows)
        if py(REPO / "code" / "knn" / "emit_finalgrid.py",
              "--root", REPO / "results" / "local" / "clean",
              "--overlay", args.overlay, "--outdir", rows) != 0:
            return 1
        # full-eval rows must use the same frozen picks as the main table;
        # emit_dclean.py refuses unless both C2 reruns are already on disk
        emit_dclean = REPO / "code" / "knn" / "emit_dclean.py"
        if (args.overlay / "GDELT_dclean_TCE_locked2.json").exists():
            if py(emit_dclean, "--dir", args.overlay, "--outdir", rows) != 0:
                return 1
        else:
            print("[skip] tab:dclean rows (Stage C2 still running)")

    # fresh copy of the *source* manuscript, never the previous revision
    if not SRC_TEX.exists():
        print(f"[abort] source manuscript missing: {SRC_TEX}")
        return 1
    WORK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC_TEX, WORK)
    print(f"[copy] {SRC_TEX.name} -> {WORK}")

    if py(REPO / "scripts" / "patch_paper.py", "--tex", WORK, "--rows", rows,
          "--impact", REPO / "results" / "local" / "filter_impact.json",
          "--picks", REPO / "results" / "local" / "pick_compare.json",
          "--repick", REPO / "results" / "local" / "repick.json",
          "--with-dclean") != 0:
        return 1

    out_tex = OUT_DIR / OUT_NAME
    if py(REPO / "scripts" / "patch_round2.py", "--tex", WORK,
          "--rows", rows, "--out", out_tex) != 0:
        return 1

    if args.no_compile:
        print(f"[skip] compile; manuscript at {out_tex}")
        return 0

    tex = out_tex.read_text(encoding="utf-8")
    for tok in ("@@WIDE@@", "@@SEEDICE@@"):
        if tok in tex:
            print(f"[abort] unsubstituted token {tok} left in output")
            return 1

    # the manuscript and its assets already live next to each other; copying is
    # only needed when the build is redirected elsewhere
    if ASSETS.is_dir() and ASSETS.parent.resolve() != OUT_DIR.resolve():
        dst = OUT_DIR / "assets"
        dst.mkdir(exist_ok=True)
        for f in ASSETS.iterdir():
            if f.is_file():
                shutil.copyfile(f, dst / f.name)

    env = dict(os.environ)
    env["PATH"] = (r"C:\Users\Anonymous\AppData\Local\Programs\MiKTeX"
                   r"\miktex\bin\x64;" + env.get("PATH", ""))
    for i in (1, 2):
        rc = run(["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                  OUT_NAME], cwd=str(OUT_DIR), env=env,
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"[xelatex] pass {i} rc={rc}")
        if rc != 0:
            return 1

    log = (OUT_DIR / OUT_NAME.replace(".tex", ".log")).read_text(
        encoding="utf-8", errors="replace")
    bang = len(re.findall(r"(?m)^!", log))
    missing = log.count("Missing character")
    over = [float(m) for m in re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)]
    pages = re.findall(r"Output written on .*?\((\d+) pages", log)
    stale = ["未核实", "待核实", "缺对应", "反推", "0.408670", "0.406124",
             "四个组合中顶", "表内最高", "11 个位置", "事实 ID", "oracle"]
    hits = {w: n for w in stale if (n := tex.count(w))}
    print(f"[audit] stale phrases: {hits if hits else 'none'}")
    print(f"[check] pages={pages[-1] if pages else '?'} bang={bang} "
          f"missing={missing} overfull_max={max(over) if over else 0:.1f}pt")
    return 0 if (bang == 0 and missing == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
