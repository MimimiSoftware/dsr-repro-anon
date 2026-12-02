"""Verify that main_v8.tex carries the three-seed / full-scale numbers.

Checks (all must pass):
 A. tab:dcleanfull cells match work/v8_numbers.json (mean over available seeds)
 B. tab:freq cells match work/v8_freq.json
 C. tab:seen rows match results/local/seen/*.json means
 D. tab:clean is still the seed0 five-arm batch (caption says seed0, and its
    numbers equal the seed0 files) -- guards against a silent mixed batch
 E. no stale "seed0" claim in tab:seen / tab:freq / tab:dcleanfull captions
 F. every \\ref in the tex resolves (grep the build log for "undefined")
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5"
TEX = SRC / "main_v8.tex"
LOG = Path.home() / "AppData" / "Local" / "Temp" / "v8build" / "main_win.log"

fails: list[str] = []
checks = 0


def ok(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


def float_in(hay: str, v: float, digits: int = 4) -> bool:
    s = f"{v:.{digits}f}"
    return re.search(re.escape(s) + r"(?!\d)", hay) is not None


def float_block(tex: str, label: str) -> str:
    i = tex.index(f"\\label{{{label}}}")
    a = tex.rindex("\\begin{table*}", 0, i)
    b = tex.index("\\end{table*}", i)
    return tex[a:b]


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    nums = json.loads((ROOT / "work" / "v8_numbers.json").read_text(encoding="utf-8"))
    freq = json.loads((ROOT / "work" / "v8_freq.json").read_text(encoding="utf-8"))

    # A. dclean full-scale
    blk = float_block(tex, "tab:dcleanfull")
    for r in nums["dclean_full"]:
        for key in ("base", "cp", "dr", "both"):
            ok(float_in(blk, r[key]), f"[A] tab:dcleanfull {r['backbone']} {key}={r[key]:.4f} missing")
        ok(r["n_seeds"] >= 1, "[A] dclean_full has no seeds")
    names = sum(1 for r in nums["dclean_full"] if r["n_seeds"] > 1)
    ok(("$\\pm$" in blk) == (names > 0), "[A] pm marker inconsistent with seed count")

    # B. freq
    blk = float_block(tex, "tab:freq")
    for combo, rows in freq.items():
        for var in ("cp_default", "cp_flat", "cp_flat_beta", "cp_notime_bonus_off"):
            v = rows[var]
            ok(float_in(blk, v["mean"]), f"[B] tab:freq {combo} {var} {v['mean']:+.4f} missing")
            ok(v["n_seeds"] >= 2, f"[B] tab:freq {combo} {var} has only {v['n_seeds']} seed(s)")

    # C. seen -- schema: {dataset, backbone, n_seeds, seen_n, unseen_n,
    #                     seen_delta[seed], unseen_delta[seed], unseen_share[seed]}
    blk = float_block(tex, "tab:seen")
    for row in nums["seen"]:
        label = f"{row['dataset']}/{row['backbone']}"
        ok(row["n_seeds"] >= 2, f"[C] tab:seen {label} has only {row['n_seeds']} seed(s)")
        for arm in ("seen_delta", "unseen_delta"):
            m = st.mean(row[arm])
            ok(float_in(blk, m) or float_in(blk, m, 5),
               f"[C] tab:seen {label} {arm} mean {m:+.4f} missing")

    # D. tab:clean stays the seed0 five-arm batch.
    #    ICEWS rows come from results/local/clean/, GDELT rows from the E2
    #    extended-grid batch results/local/clean_e2/ (the joint optimum for
    #    GDELT/TCompoundE moved from (2,12) to (20,80) there: 0.4043 -> 0.4075).
    blk = float_block(tex, "tab:clean")
    ok("seed0" in blk, "[D] tab:clean caption no longer says seed0")
    src = {"ICEWS14": "clean", "ICEWS05-15": "clean",
           "GDELT": "clean_e2"}
    for ds, bb in (("ICEWS14", "TeRDy"), ("GDELT", "TCompoundE")):
        p = ROOT / "results" / "local" / src[ds] / f"{ds}_{bb}_test.json"
        js = json.loads(p.read_text(encoding="utf-8"))
        v = js["picks"]["both"]["all"]
        ok(float_in(blk, v), f"[D] tab:clean {ds}/{bb} both {v:.4f} missing ({src[ds]})")

    # E. stale captions
    for label in ("tab:seen", "tab:freq", "tab:dcleanfull"):
        cap = re.search(r"\\caption\{(.*?)\}\n", float_block(tex, label), re.S)
        text = cap.group(1) if cap else ""
        ok("seed0" not in text, f"[E] {label} caption still claims seed0")
        ok("三种子" in text or "种子" in text or "个种子" in text,
           f"[E] {label} caption does not mention seeds")

    # F. refs
    if LOG.exists():
        log = LOG.read_text(encoding="utf-8", errors="replace")
        undef = re.findall(r"Reference `([^']+)' on page \d+ undefined", log)
        ok(not undef, f"[F] undefined references: {sorted(set(undef))}")
        pages = re.search(r"Output written on .*?\((\d+) pages?", log)
        ok(bool(pages), "[F] no page count in log")
    else:
        ok(False, f"[F] build log missing at {LOG}")

    print(f"verify_v8: {checks} checks, {checks - len(fails)} pass, {len(fails)} fail")
    for f in fails:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()