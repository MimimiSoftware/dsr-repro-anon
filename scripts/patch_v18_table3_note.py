# -*- coding: utf-8 -*-
"""v18: state why the public-GDELT block of Table 3 has no TCompoundE row.

Reviewer-facing question: "公开的只有 TeRDy 吗？没有 TCompoundE 吗？"
Answer: there is no TCompoundE checkpoint trained on the public split.  All nine
TCompoundE runs were trained on the D-clean split, and scoring a D-clean
checkpoint on the public split would be contaminated, because the public TEST
set contains 86,737 / 341,961 facts that are literally present in public TRAIN
(= facts the D-clean split removed from its own test set).  This script adds one
sentence to the Table 3 note saying exactly that, and a matching clause to the
paragraph that introduces the table.

Usage:
    python scripts/patch_v18_table3_note.py [--dry-run]
"""
from __future__ import annotations

import argparse
from pathlib import Path

PKG = Path(r"C:\Users\Anonymous\Documents\ChatGPT\RDS\outputs\DSR_v13_双栏附录源码与数据")
BASE = PKG / "work" / "v12_base.tex"

OLD_NOTE = r"各臂在对应 seed 的 VALID-1 独立选参。GDELT 两种划分不得混算。"
NEW_NOTE = (
    r"各臂在对应 seed 的 VALID-1 独立选参。GDELT 两种划分不得混算。"
    r"公开划分只列 TeRDy：本工作所有 TCompoundE 检查点均在 D-clean 划分上训练，"
    r"而公开 TEST 中有 $86{,}737/341{,}961=25.36\%$ 的事实逐字存在于公开 TRAIN，"
    r"用 D-clean 检查点在该划分上评测会与训练事实重叠，不能作为可比行。"
)

OLD_BODY = r"表~\ref{tab:clean} 将六个 D-clean 组合及公开 GDELT 的全量结果统一列示。"
NEW_BODY = (
    r"表~\ref{tab:clean} 将六个 D-clean 组合及公开 GDELT（仅 TeRDy）的全量结果统一列示。"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    text = BASE.read_text(encoding="utf-8")
    assert text.count(OLD_NOTE) == 1, f"note anchor count = {text.count(OLD_NOTE)}"
    assert text.count(OLD_BODY) == 1, f"body anchor count = {text.count(OLD_BODY)}"
    text = text.replace(OLD_NOTE, NEW_NOTE).replace(OLD_BODY, NEW_BODY)

    if a.dry_run:
        print(f"[dry-run] {len(BASE.read_text(encoding='utf-8'))} -> {len(text)} chars")
        return

    bak = BASE.with_suffix(".tex.bak_v17")
    if not bak.exists():
        bak.write_text(BASE.read_text(encoding="utf-8"), encoding="utf-8")
    BASE.write_text(text, encoding="utf-8")
    print(f"[ok] {BASE} {len(text)} chars; backup {bak.name}")


if __name__ == "__main__":
    main()
