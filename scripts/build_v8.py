"""Compile main_v8.tex on Windows (macOS fonts replaced) and report sanity metrics.

Usage: python scripts/build_v8.py [--tex main_v8.tex] [--dir %TEMP%/v8build]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5"
XELATEX = Path(
    r"C:\Users\Anonymous\AppData\Local\Programs\MiKTeX\miktex\bin\x64\xelatex.exe"
)
FONT_MAP = {
    "Songti SC": "SimSun",
    "Heiti SC": "SimHei",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default="main_v8.tex")
    ap.add_argument("--dir", default=str(Path.home() / "AppData" / "Local" / "Temp" / "v8build"))
    args = ap.parse_args()

    src_tex = SRC / args.tex
    if not src_tex.exists():
        raise SystemExit(f"[abort] {src_tex} not found; run patch_v8.py first")
    text = src_tex.read_text(encoding="utf-8")
    for a, b in FONT_MAP.items():
        text = text.replace(a, b)
    build = Path(args.dir)
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    # assets are referenced relatively; mirror them
    for name in ("assets",):
        shutil.copytree(SRC / name, build / name)
    for extra in SRC.glob("*.bib"):
        shutil.copy2(extra, build / extra.name)
    tex = build / "main_win.tex"
    tex.write_text(text, encoding="utf-8")

    for i in (1, 2):
        r = subprocess.run(
            [str(XELATEX), "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=build, capture_output=True, text=True, errors="replace", timeout=1800,
        )
        print(f"[pass {i}] rc={r.returncode}")

    log = (build / "main_win.log").read_text(encoding="utf-8", errors="replace")
    bang = [ln for ln in log.splitlines() if ln.startswith("!")]
    miss = re.findall(r"Missing character: .*", log)
    over = [ln for ln in log.splitlines() if "Overfull \\hbox" in ln]
    big = [ln for ln in over if re.search(r"\((\d+\.\d+)pt too wide", ln) and float(re.search(r"\((\d+\.\d+)pt", ln).group(1)) > 20]
    pages = 0
    m = re.search(r"Output written on .*?\((\d+) pages?", log)
    if m:
        pages = int(m.group(1))
    pdf = build / "main_win.pdf"
    print(f"[result] pages={pages} bang={len(bang)} missing={len(miss)} overfull>20pt={len(big)} "
          f"pdf={'%.2f MB' % (pdf.stat().st_size / 1e6) if pdf.exists() else 'MISSING'}")
    for ln in bang[:8]:
        print("  ", ln)
    for ln in miss[:5]:
        print("  ", ln)


if __name__ == "__main__":
    main()