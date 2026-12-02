"""Patch README numbers/protocol after the reviewer flagged the subsample-vs-full mismatch."""

import io

README = "README.md"

txt = io.open(README, encoding="utf-8").read()

OLD_TABLE = """| backbone | ICEWS14 | ICEWS05-15 | GDELT (fact-disjoint) |
|---|---|---|---|
| TeRDy (frozen) | 0.6466 | 0.6979 | 0.3276 |
| + DSR | **0.6511** | **0.7038** | **0.4073** |
| TCompoundE (authors' HP) | 0.6433 | 0.6923 | 0.2863 |
| + DSR | **0.6494** | **0.6995** | **0.4114** |
| TNTComplEx | 0.6192 | 0.6814 | 0.3131 |
| + DSR | 0.6283 | **0.6872** | 0.4163 |

Gains are measured against the strongest *single* channel, not against the
backbone; they shrink as the backbone becomes stronger and vanish when the
backbone's time parameterisation already encodes what the CP prior provides
(TNTComplEx). See `docs/` notes for the paired bootstrap intervals."""

NEW_TABLE = """These are the numbers of the manuscript (Table 4, full TEST, three-seed
means, filtered, both directions):

| backbone | ICEWS14 | ICEWS05-15 | GDELT (D-clean, full TEST) |
|---|---|---|---|
| TeRDy | 0.6465 | 0.6980 | 0.3309 |
| TeRDy + DSR | **0.6506** | **0.7035** | **0.4137** |
| TCompoundE (authors' HP) | 0.6433 | 0.6923 | 0.2863 |
| TCompoundE + DSR | **0.6494** | **0.6995** | **0.4114** |

`scripts/_six_rows.py` reproduces the TCompoundE and TNTComplEx rows of the
paper's Table 3 and Table 4 from the shipped rank dumps; the three TeRDy rows
come from `results/local/clean_report.json` (see `REPRODUCE.md`).

**Do not confuse this table with the diagnostic subsample.** Two numbers that
appear elsewhere in this repository — backbone `0.3276` and DSR `0.4073` on
GDELT — are from the fixed **31,546-query stride-16 subsample** of D-clean
GDELT, which is used only for CP/kernel sweeps and timing. The paper reports
the **full 504,718 queries**; the corresponding values are `0.3309` and
`0.4137`. The two protocols differ by ~0.006 MRR and must never be mixed in one
row.

Gains are measured against the strongest *single* channel, not against the
backbone; they shrink as the backbone becomes stronger and vanish when the
backbone's time parameterisation already encodes what the CP prior provides
(TNTComplEx). See `REPRODUCE.md` for the paired bootstrap intervals."""

if OLD_TABLE not in txt:
    raise SystemExit("[abort] README section 6 table not found verbatim")

txt = txt.replace(OLD_TABLE, NEW_TABLE)

OLD_POINTER = """Every number in the paper can be regenerated this way; `docs/reproduction_matrix.md`
maps each table to the file and the script that produces it."""

NEW_POINTER = """`REPRODUCE.md` is the entry document: it lists, for every item of the current
manuscript (Tables 1-4, appendix tables, Figures 1-5), the artifact file, the
script, the exact command and the expected number, together with the
statistical protocol. `docs/reproduction_matrix.md` is a legacy matrix kept for
the 2026-11-12 draft and no longer matches the manuscript numbering."""

if OLD_POINTER not in txt:
    raise SystemExit("[abort] README pointer paragraph not found verbatim")

txt = txt.replace(OLD_POINTER, NEW_POINTER)

io.open(README, "w", encoding="utf-8", newline="\n").write(txt)
print("[patched] README.md")
