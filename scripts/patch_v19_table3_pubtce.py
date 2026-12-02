#!/usr/bin/env python
"""Add the public-split GDELT x TCompoundE row to table 3 (tab:clean).

Rewrites work/v12_base.tex in the v13 delivery package. Three edits:
  1. insert `GDELT (公开) / TCompoundE & 683,922 & ...` right below the
     existing `GDELT (公開) / TeRDy` row, using the 3-seed mean;
  2. replace the v18 note sentence ("公開划分只列 TeRDy: ...") with a note that
     explains both public rows were trained on the public split;
  3. update the prose that said "公开 GDELT（仅 TeRDy）".

Run from the delivery package root (so that work/build_v13.py finds the base),
or pass --pkg.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

RDS = Path(r"C:\Users\Anonymous\Documents\ChatGPT\RDS")
PKG = RDS / "outputs" / "DSR_v13_双栏附录源码与数据"
REPO = Path(r"C:\Users\Anonymous\Desktop\知识图谱演讲\dsr_repro")

ROW_ANCHOR = "GDELT (公开) / TeRDy & 683,922 &"
NOTE_OLD = (
    "公开划分只列 TeRDy：本工作所有 TCompoundE 检查点均在 D-clean 划分上训练，"
    "而公开 TEST 中有 $86{,}737/341{,}961=25.36\\%$ 的事实逐字存在于公开 TRAIN，"
    "用 D-clean 检查点在该划分上评测会与训练事实重叠，不能作为可比行。"
)
NOTE_NEW = (
    "公开划分的两行都在公开划分上重新训练（TCompoundE 为三个种子平均）；"
    "其余 TCompoundE 行在 D-clean 划分上训练。公开 TEST 中有 "
    "$86{,}737/341{,}961=25.36\\%$ 的事实逐字存在于公开 TRAIN，"
    "因此该划分的绝对水平明显高于 D-clean，两种划分不得混算，"
    "跨划分也不做减法。"
)
PROSE_OLD = "将六个 D-clean 组合及公开 GDELT（仅 TeRDy）的全量结果统一列示"
PROSE_NEW = "将六个 D-clean 组合及公开 GDELT 两行（TeRDy、TCompoundE）的全量结果统一列示"


def arm(js: dict, name: str):
    arms = js.get("arms") or {}
    v = arms.get(name)
    if isinstance(v, list):
        return v[0].get("all") if v else None
    if isinstance(v, dict):
        return v.get("all")
    return None


def collect(seed_dir: Path, seeds):
    rows = []
    for s in seeds:
        p = seed_dir / f"s{s}_test.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text(encoding="utf-8"))
        pure = seed_dir / f"s{s}_test_pure.json"
        pr = None
        if pure.exists():
            ev = json.loads(pure.read_text(encoding="utf-8")).get("evidence_only") or []
            if ev:
                pr = ev[0].get("all")
        rows.append(
            {
                "seed": s,
                "n": t.get("n_q"),
                "base": (t.get("base") or {}).get("all"),
                "cp": arm(t, "cp"),
                "dr": arm(t, "dr"),
                "both": arm(t, "both"),
                "pure": pr,
                "cfg": (t.get("picks") or {}).get("both"),
            }
        )
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default=str(PKG))
    ap.add_argument("--dir", default=str(REPO / "results" / "local" / "pub_tce"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rows = collect(Path(a.dir), a.seeds)
    if not rows:
        print("[abort] no pub_tce results found")
        return 2
    m = {k: mean([r[k] for r in rows]) for k in ("base", "cp", "dr", "both", "pure")}
    n_q = {r["n"] for r in rows}
    if len(n_q) != 1:
        print(f"[abort] n_q differs across seeds: {n_q}")
        return 2
    n = n_q.pop()
    gap = m["both"] - max(m["base"], m["cp"], m["dr"], m["pure"])
    print(f"[seeds] {[r['seed'] for r in rows]}  n={n}")
    for k, v in m.items():
        print(f"  {k:5s} {v:.6f}")
    print(f"  gap(DSR-best single) {gap:+.6f}")
    print(f"  cfg per seed: {[r['cfg'] for r in rows]}")

    row = (
        f"GDELT (公开) / TCompoundE & {n:,} & {m['base']:.4f} & {m['cp']:.4f} & "
        f"{m['dr']:.4f} & {m['both']:.4f} & {m['pure']:.4f} \\\\"
    )
    print(f"[row] {row}")

    base = Path(a.pkg) / "work" / "v12_base.tex"
    text = base.read_text(encoding="utf-8")

    # 1. insert the row after the public TeRDy row
    i = text.find(ROW_ANCHOR)
    if i < 0:
        print("[abort] row anchor not found")
        return 2
    j = text.find("\n", i)
    text = text[: j + 1] + row + "\n" + text[j + 1 :]

    # 2. note sentence
    if text.count(NOTE_OLD) != 1:
        print(f"[abort] note anchor count={text.count(NOTE_OLD)}")
        return 2
    text = text.replace(NOTE_OLD, NOTE_NEW)

    # 3. prose
    if text.count(PROSE_OLD) != 1:
        print(f"[abort] prose anchor count={text.count(PROSE_OLD)}")
        return 2
    text = text.replace(PROSE_OLD, PROSE_NEW)

    if a.dry_run:
        print(f"[dry-run] would write {len(text)} chars")
        return 0
    bak = base.with_suffix(".tex.bak_v18")
    if not bak.exists():
        bak.write_text(base.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[bak] {bak}")
    base.write_text(text, encoding="utf-8")
    print(f"[size] {len(text)} chars -> {base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
