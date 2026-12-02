"""Fix the one cross-batch row in tab:coverage / tab:agreement.

ICEWS05-15 / TCompoundE no_history (and cp_empty) had dr/both = 0.3327, which comes
from buckets2, while its few_1_9 and many_10plus rows come from buckets3
(dr=0.3337).  Unify to buckets3 so the whole row shares one selection batch.
"""
from pathlib import Path
import sys

SRC = Path(sys.argv[1])
DST = Path(sys.argv[2])
s = SRC.read_text(encoding="utf-8")

REPL = [
    # tab:coverage -- no_history row
    (r"ICEWS05-15 / TCompoundE & no\_history & 574 & 0.3225 & 0.3327 & 0.3327 & +0.0000 \\",
     r"ICEWS05-15 / TCompoundE & no\_history & 574 & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\"),
    # tab:agreement -- cp_empty row
    (r"ICEWS05-15 / TCompoundE & cp\_empty & 574 & 0.6\% & 0.3225 & 0.3327 & 0.3327 & +0.0000 \\",
     r"ICEWS05-15 / TCompoundE & cp\_empty & 574 & 0.6\% & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\"),
    # caption: state the selection rule so the batch provenance is reproducible
    ("该表只用于说明覆盖度与增益的关系，不参与主表比较。}",
     "每行的三个桶取自同一选参批次（在三个历史批次中取双源 TEST MRR 与该批次最接近、"
     "且三个桶齐全的一行），因此同一行内不混用批次。该表只用于说明覆盖度与增益的关系，"
     "不参与主表比较。}"),
]

for old, new in REPL:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"[abort] anchor found {n} time(s): {old[:60]!r}")
    s = s.replace(old, new)

DST.write_text(s, encoding="utf-8", newline="\n")
print(f"[ok] {SRC.name} -> {DST.name}: 3 replacements, {len(s)} chars")
