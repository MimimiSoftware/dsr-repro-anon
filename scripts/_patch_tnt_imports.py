"""Add build_backbone to the `from models import ...` line of every knn module
that now calls it.  The import sits inside a function (`    from models import ...`),
so the indentation has to be preserved.  Idempotent."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "code/knn/bucket_ranks.py",
    "code/knn/cache_scores.py",
    "code/knn/clean_eval.py",
    "code/knn/cp_dr_lean.py",
    "code/knn/cp_only.py",
    "code/knn/dense_knn_gpu.py",
    "code/knn/dense_knn_retune.py",
    "code/knn/dense_knn_stream.py",
    "code/knn/diag_filter_leak.py",
    "code/knn/dr_only.py",
    "code/knn/eval_backbone_test.py",
]
PAT = re.compile(r"^(\s*)from models import ([^#\n]+?)(\s*#.*)?$", re.M)

for rel in FILES:
    p = ROOT / rel
    text = p.read_text(encoding="utf-8")
    if re.search(r"from models import[^\n]*build_backbone", text):
        print(f"[skip] {rel}")
        continue

    def repl(m):
        indent = m.group(1)
        names = [n.strip() for n in m.group(2).split(",") if n.strip()]
        if "build_backbone" not in names:
            names.append("build_backbone")
        tail = m.group(3) or ""
        return indent + "from models import " + ", ".join(names) + tail

    new, n = PAT.subn(repl, text, count=1)
    assert n == 1, f"{rel}: no models import"
    p.write_text(new, encoding="utf-8")
    print(f"[ok] {rel}")
