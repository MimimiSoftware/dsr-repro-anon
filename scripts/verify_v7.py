"""Verify v7: GDELT dual-source row now carries the full-TEST 3-seed means."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

SRC = Path(os.environ["V5_SRC"])
BUILD = Path(os.environ["V7B"])
PDFTOTEXT = Path(
    r"C:\Users\Anonymous\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdftotext.exe"
)

EXPECT = ["0.5585", "0.4800", "0.5958", "0.7021"]
FORBID = ["0.5629", "0.4864", "0.5988"]

fails: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("[ok]   " if ok else "[FAIL] ") + msg)
    if not ok:
        fails.append(msg)


# 1. tex row
main = (SRC / "main_v7.tex").read_text(encoding="utf-8")
rows = [ln for ln in main.split("\n") if "DSR（本文，双源）" in ln]
check(len(rows) == 1, f"exactly one dual row in main_v7.tex (found {len(rows)})")
row = rows[0]
for v in EXPECT:
    check(v in row, f"row contains {v}")
for v in FORBID:
    check(v not in row, f"row no longer contains {v}")
check("$^\\dagger$" not in row, "row has no subsample dagger")

# 2. ICEWS columns untouched
for v in ["0.6506", "0.5689", "0.7007", "0.8013", "0.7035", "0.6225", "0.7561", "0.8495"]:
    check(v in row, f"ICEWS cell {v} preserved")

# 3. csv
csv = (SRC / "assets" / "literature_original_full_v7.csv").read_text(encoding="utf-8-sig")
csv_rows = [ln for ln in csv.split("\n") if ln.startswith("DSR（本文，双源）")]
check(len(csv_rows) == 1, "csv has one dual row")
cells = csv_rows[0].split(",")
check(cells[1:13] == ["0.5585", "0.4800", "0.5958", "0.7021",
                      "0.6506", "0.5689", "0.7007", "0.8013",
                      "0.7035", "0.6225", "0.7561", "0.8495"],
      "csv row matches tex row")

# 4. supplement
supp = (SRC / "supplement_v7.tex").read_text(encoding="utf-8")
check("0.5585" in supp and "0.5629" not in supp, "supplement GDELT dual row updated")
check("683,922" in supp, "supplement states full-test scope")

# 5. PDF text
out = BUILD / "main_win.txt"
if not out.exists():
    subprocess.run([str(PDFTOTEXT), "-layout", str(BUILD / "main_win.pdf"), str(out)], check=True)
text = out.read_text(encoding="utf-8", errors="replace")
for v in ["0.5585", "0.4800", "0.5958", "0.7021", "0.5484", "0.0101", "0.0923"]:
    check(v in text, f"PDF text contains {v}")
for v in ["0.5629", "0.4864", "0.5988", "0.5544"]:
    check(v not in text, f"PDF text no longer contains {v}")

# 6. page count / table page
log = (BUILD / "main_win.log").read_text(encoding="utf-8", errors="replace")
pages = re.search(r"Output written on .*\((\d+) pages", log)
check(bool(pages) and pages.group(1) == "18", f"18 pages (got {pages.group(1) if pages else '?'})")
check(len(re.findall(r"(?m)^! ", log)) == 0, "no LaTeX errors")
check("Missing character" not in log, "no missing characters")
aux = (BUILD / "main_win.aux").read_text(encoding="utf-8", errors="replace")
m = re.search(r"\\newlabel\{tab:public\}\{\{[^}]*\}\{(\d+)\}", aux)
check(bool(m) and m.group(1) == "6", f"tab:public on page 6 (got {m.group(1) if m else '?'})")

print()
if fails:
    sys.exit(f"verify_v7: {len(fails)} check(s) failed")
print("verify_v7: all checks passed")
