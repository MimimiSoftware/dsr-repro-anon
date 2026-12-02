"""Make the canonical reproduction scripts independent of the machine that produced them.

The scripts under scripts/ were written while running on a remote box whose code lived in
/root/dsr, so four of them hard-coded that prefix.  Anyone cloning the repository elsewhere
hit FileNotFoundError on the first run.  This patch resolves the repository root from the
script location instead, with DSR_ROOT as an optional override.
"""
import io
import os
import sys

NEW_DEFAULT = (
    'DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))\n'
    'ROOT = os.environ.get("DSR_ROOT", DEFAULT_ROOT)\n'
)

PATCHES = {
    "scripts/_six_rows.py": [
        (
            'ROOT = "/root/dsr/results/local/tce_paper"',
            'ROOT = os.path.join(\n'
            '    os.environ.get("DSR_ROOT",\n'
            '                   os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),\n'
            '    "results", "local", "tce_paper",\n'
            ')\n',
        ),
        (
            'json.dump(out, open("/root/dsr/results/local/tce_paper/six_rows_summary.json", "w"), indent=1)',
            'json.dump(out, open(os.path.join(ROOT, "six_rows_summary.json"), "w"), indent=1)',
        ),
    ],
    "scripts/hk_all_arms.py": [
        ('ROOT = os.environ.get("DSR_ROOT", "/root/dsr")', NEW_DEFAULT.rstrip("\n")),
    ],
    "scripts/paired_ci_all.py": [
        ('ROOT = os.environ.get("DSR_ROOT", "/root/dsr")', NEW_DEFAULT.rstrip("\n")),
    ],
    "scripts/_tables18_19.py": [
        ('ROOT = "/root/dsr"', NEW_DEFAULT.rstrip("\n")),
    ],
}

rc = 0
for path, pairs in PATCHES.items():
    if not os.path.exists(path):
        print(f"[skip] {path} missing")
        rc = 1
        continue
    txt = io.open(path, encoding="utf-8").read()
    for old, new in pairs:
        if old not in txt:
            print(f"[MISS] {path}: {old[:60]}")
            rc = 1
            continue
        txt = txt.replace(old, new)
    io.open(path, "w", encoding="utf-8", newline="\n").write(txt)
    print(f"[patched] {path}")

# every patch needs `os` imported before use; all four already import os, assert it
for path in PATCHES:
    head = io.open(path, encoding="utf-8").read()
    if "import os" not in head:
        print(f"[warn] {path} does not import os")
        rc = 1
sys.exit(rc)
