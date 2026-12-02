"""Widen every `--backbone` argparse choice list so TNTComplEx can be passed.
The ternary -> build_backbone refactor dropped the argparse constraint update."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "code/knn/bucket_ranks.py",
    "code/knn/cp_only.py",
    "code/knn/dr_only.py",
    "code/knn/clean_eval.py",
    "code/knn/diag_filter_leak.py",
    "code/knn/cache_scores.py",
    "code/knn/cp_dr_lean.py",
    "code/knn/eval_backbone_test.py",
    "code/backbone/eval_test.py",
]
PAT = re.compile(r"""choices=\[("TeRDy"|'TeRDy')\s*,\s*("TCompoundE"|'TCompoundE')\]""")

for rel in FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"[missing] {rel}")
        continue
    text = p.read_text(encoding="utf-8")
    if "TNTComplEx" in text and re.search(r"choices=\[[^\]]*TNTComplEx", text):
        print(f"[skip] {rel}")
        continue
    new, n = PAT.subn("choices=['TeRDy', 'TCompoundE', 'TNTComplEx']", text)
    if n:
        p.write_text(new, encoding="utf-8")
        print(f"[ok] {rel} ({n} place)")
    else:
        print(f"[none] {rel}")
