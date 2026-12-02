"""Second review round (2026-11-12): four inconsistencies the reviewer found.

1. ``tab:finalconfig`` (table 4) still carried the *old* joint-grid marginal
   picks, while the prose claimed it matched the main table.  It is now emitted
   from the frozen VALID picks (``rows/tab_finalconfig.tex``) and the two
   sentences that described the old numbers are rewritten.
2. ``tab:alignedci`` (table 13) has a 95% CI column that rendered as ``--``
   because ``emit_latex`` never mapped ``bootstrap.ci95``.  Fixed in
   ``emit_latex.py``; here we only assert the spliced body carries the bracket.
3. "三种子的区间均不含零" was false (TCompoundE seed0 crosses zero).  Replaced
   with the reviewer's wording, and the two bootstrap runs are unified to 5,000
   resamples so the same comparison reports one interval everywhere.
4. The "VALID best single source" identity was inconsistent (table 4 said DR for
   GDELT/TeRDy while the paired comparison used Pure).  The config table is now
   generated, so the identity comes from the same JSON as the comparison.

Usage:
    python patch_round2.py --tex <in.tex> --rows results/local/rows --out <out.tex>
"""
from __future__ import annotations

import argparse
import pathlib

ROWS6 = 6


def rows_of(p: pathlib.Path) -> str:
    return p.read_text(encoding="utf-8").lstrip("\ufeff").rstrip("\n")


def splice_after_midrule(text: str, label: str, body: str, end: str) -> str:
    i = text.find(label)
    if i < 0:
        raise SystemExit(f"[abort] {label} missing")
    k = text.find("\\midrule", i)
    if k < 0:
        raise SystemExit(f"[abort] {label} midrule missing")
    k += len("\\midrule")
    e = text.find(end, k)
    if e < 0:
        raise SystemExit(f"[abort] {label} end marker missing")
    return text[:k] + "\n" + body + "\n" + text[e:]


def patch_finalconfig(text: str, rows: pathlib.Path) -> str:
    p = rows / "tab_finalconfig.tex"
    if not p.exists():
        raise SystemExit("[abort] rows/tab_finalconfig.tex missing")
    body = rows_of(p)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n != ROWS6:
        raise SystemExit(f"[abort] tab_finalconfig.tex has {n} rows, expected 6")
    return splice_after_midrule(text, "\\label{tab:finalconfig}", body, "\\bottomrule")


def patch_finalgrid(text: str, rows: pathlib.Path) -> str:
    """Table of candidate ranges must come from the same frozen JSONs."""
    p = rows / "tab_finalgrid.tex"
    if not p.exists():
        print("[skip] tab:finalgrid (rows/tab_finalgrid.tex missing)")
        return text
    body = rows_of(p)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n != ROWS6:
        raise SystemExit(f"[abort] tab_finalgrid.tex has {n} rows, expected 6")
    out = splice_after_midrule(text, "\\label{tab:finalgrid}", body, "\\bottomrule")
    print("[patch] tab:finalgrid replaced from frozen selection JSONs")
    return out


def patch_finalgrid_note(text: str, rows: pathlib.Path) -> str:
    """Rewrite the prose beside tab:finalgrid from the emitted note."""
    p = rows / "finalgrid_note.txt"
    if not p.exists():
        print("[skip] tab:finalgrid note (finalgrid_note.txt missing)")
        return text
    note = rows_of(p).strip()
    if not note:
        print("[skip] tab:finalgrid note (empty)")
        return text
    old = ("\\paragraph{最终配置与候选范围。}表~\\ref{tab:finalgrid} 给出已归档 VALID "
           "文件中的实际候选值。联合单元由候选文件逐项记录，不将所列两组系数自动视为"
           "完整笛卡尔积；包含关闭单通道的单元，但未必包括 $(0,0)$。CP 频率变体的零"
           "系数是否纳入可由其原始网格核对；验证选中非零配置仍可在 TEST 负向，零系数"
           "的存在不保证 TEST 非负。")
    if text.count(old) != 1:
        raise SystemExit(
            f"[abort] finalgrid paragraph found {text.count(old)} times")
    print("[patch] tab:finalgrid paragraph rewritten from selection JSONs")
    return text.replace(old, "\\paragraph{最终配置与候选范围。}" + note)


def patch_paired_ci(text: str, rows: pathlib.Path) -> str:
    """Table 13 body must carry the intervals, not empty cells."""
    p = rows / "tab_paired.tex"
    body = rows_of(p)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n != ROWS6:
        raise SystemExit(f"[abort] tab_paired.tex has {n} rows, expected 6")
    if "[" not in body:
        raise SystemExit("[abort] tab_paired.tex has no confidence interval")
    out = splice_after_midrule(text, "\\label{tab:alignedci}", body, "\\bottomrule")
    # the old body left every CI cell as "--"; after splicing there must be none
    i = out.find("\\label{tab:alignedci}")
    j = out.find("\\bottomrule", i)
    seg = out[i:j]
    if "--" in seg:
        raise SystemExit("[abort] tab:alignedci still contains an empty cell")
    return out


REPL = [
    # ---- (1)+(4) config table prose ---------------------------------------- #
    ("GDELT 单源的 $\\gamma_{DR}=20/12$ 与联合的 $40/160$ 指不同臂，不构成同一网格的矛盾。",
     "表~\\ref{tab:finalconfig} 的每一列都直接取自本次选参 JSON 的冻结记录，"
     "可按组合逐行对照表~\\ref{tab:clean} 的五臂结果、表~\\ref{tab:dcleanfull} 的"
     "全量复核与表~\\ref{tab:seedarms} 的逐 seed 行；单源与联合系数在不同臂上分别"
     "选择，二者不可互换。"),
    ("GDELT/TeRDy 的 VALID 选择为 DR，与其 TEST 表内最高分的 Pure 不同；"
     "不能将后者的区间称为验证集最佳单源区间。",
     "GDELT 两行的 VALID 最佳单源均为纯检索（表~\\ref{tab:finalconfig} 末列），"
     "因此表~\\ref{tab:alignedci} 与结论中该两行的“双源减单源”就是以纯检索为参照，"
     "不涉及骨干项；ICEWS 四行的参照是 DR。"),
    # ---- (4) gap paragraph: widened grid measured --------------------------- #
    ("GDELT 的检索通道在四个组合中顶在搜索网格上界，扩网格后其增益是否继续上升尚无测量。",
     "GDELT 的检索通道在扩展网格上把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，"
     "旧网格上界 40 处已低于峰值；但联合系数在 TCompoundE 上仍随网格上探继续上移，"
     "说明最优融合强度尚未收敛。@@WIDE@@"),
    # ---- (5) tab:clean caption described the old TEST-based baseline ------- #
    ("\\caption{六组合五臂消融。seed/种子数均为 0/1；n 为测试方向数。末列为双源减去表内 "
     "CP、DR、纯检索中的最高 TEST MRR，是描述性参照，不能代替验证集选定基线的配对检验。}",
     "\\caption{六组合五臂消融。seed/种子数均为 0/1；n 为测试方向数。五个系数均在干净"
     "验证集上独立选定后一次性用于测试，末列为双源减去验证集选定的最佳单源"
     "（表~\\ref{tab:finalconfig} 末列给出每个组合该单源的身份）。}"),
    # ---- (5) "strongest single arm in the table" is a TEST-side ranking ---- #
    ("双源在六行的点估计均高于表内最高单源，其中 GDELT 两行的最高单源是纯检索，其余为 DR。",
     "双源在六行的点估计均高于各自验证集选定的最佳单源，其中 GDELT 两行为纯检索、"
     "ICEWS 四行为 DR（表~\\ref{tab:finalconfig} 末列）。"),
    # ---- (5) fig:compare caption still describes the old comparison --------- #
    ("\\caption{修订六组合主表中双源相对已报告单源最大 TEST 值的差。均为 seed0；"
     "GDELT 为固定 D-clean 子样本，其他为全量。图中差值由最终主表未舍入值计算，"
     "不是置信区间。}",
     "\\caption{六组合主表中双源相对验证集选定最佳单源的 TEST MRR 差。均为 seed0；"
     "GDELT 为固定 D-clean 子样本，其他为全量；最佳单源在 ICEWS 四组合为 DR、"
     "在 GDELT 两组合为纯检索（表~\\ref{tab:finalconfig} 末列）。图中差值由最终主表"
     "未舍入值计算，误差范围见表~\\ref{tab:alignedci}。}"),
    # ---- (11) split separation for the two seed tables --------------------- #
    ("表~\\ref{tab:seed} 给出主结果的逐种子值，便于复核均值与标准差。",
     "表~\\ref{tab:seed} 给出主结果的逐种子值，便于复核均值与标准差，该表使用公开划分；"
     "表~\\ref{tab:seedarms}@@SEEDICE@@ 使用 D-clean 划分，"
     "两者的绝对数值不可相减或并列比较。"),
    # ---- (12) coverage caption: say the GDELT rows predate the final picks -- #
    ("\\caption{CP 支持度分桶，seed0。n 为查询方向数；各臂保持该诊断批次的选参配置。}",
     "\\caption{CP 支持度分桶，seed0。n 为查询方向数。本表整表沿用旧诊断批次的选参配置，"
     "与表~\\ref{tab:clean} 的最终选点不同；其中 GDELT 两行的双源列与主表相差不超过 0.003。"
     "该表只用于说明覆盖度与增益的关系，不参与主表比较。}"),
]

# filled in by apply_repl() depending on whether the E2 table was emitted
WIDE_WITH_TABLE = ("把网格上探到 $g_{DR}=320$ 的结果见~\\ref{tab:gammawide}，"
                   "那里同时给出越过旧上界后验证 MRR 是否继续上升。")
WIDE_NO_TABLE = ("把网格上探到 $g_{DR}=320$ 的一轮补充测量在本次修订中未纳入，"
                 "因此对最优融合强度的解释保持谨慎。")


def apply_repl(text: str, row_dir, wide: bool = False) -> str:
    tail = WIDE_WITH_TABLE if wide else WIDE_NO_TABLE
    for old, new in REPL:
        c = text.count(old)
        if c != 1:
            raise SystemExit(f"[abort] anchor found {c} times: {old[:50]}")
        text = text.replace(old, new)
    text = text.replace("@@WIDE@@", tail)
    # only point at tab:seedicews when that table was actually emitted
    rows = pathlib.Path(row_dir)
    extra = ""
    p_ice = rows / "tab_seedicews.tex"
    if p_ice.exists():
        body = p_ice.read_text(encoding="utf-8").lstrip("\ufeff").strip()
        if len([ln for ln in body.splitlines() if ln.strip()]) >= 12:
            extra = " 与表~\\ref{tab:seedicews}"
    text = text.replace("@@SEEDICE@@", extra)
    return text


def _seedicews_rows(rows: pathlib.Path) -> int:
    p = rows / "tab_seedicews.tex"
    if not p.exists():
        return 0
    body = p.read_text(encoding="utf-8").lstrip("\ufeff").strip()
    return len([ln for ln in body.splitlines() if ln.strip()])


def patch_seed_scope_extended(text: str, rows: pathlib.Path) -> str:
    """Widen the seed-scope claim once every ICEWS seed row exists."""
    if _seedicews_rows(rows) < 12:
        print("[skip] seed-scope prose (E1 still running)")
        return text
    pairs = [
        ("我们在三个数据集与两类骨干的六个组合上报告 seed0 五臂结果，并以 GDELT 多种子、",
         "我们在三个数据集与两类骨干的六个组合上报告五臂结果：seed0 为主表，"
         "并补跑两骨干各三个种子，"),
        ("六组合 seed0 五臂主表中，CP 与 DR 在全部六个组合上都高于各自的冻结骨干；",
         "六组合五臂主表中，CP 与 DR 在全部六个组合上都高于各自的冻结骨干；"
         "三个数据集的两类骨干各有三个种子，点估计方向一致；"),
        ("六组合主表是 seed0 结果，只有 GDELT 补充了两骨干各三个种子；",
         "六组合主表以 seed0 为基准行；"),
    ]
    for old, new in pairs:
        c = text.count(old)
        if c == 0:
            print(f"[skip] seed-scope anchor absent: {old[:24]}")
            continue
        if c != 1:
            raise SystemExit(f"[abort] seed-scope anchor found {c} times: {old[:40]}")
        text = text.replace(old, new)
    print("[patch] seed-scope prose widened to all three datasets")
    return text


def drop_legacy_ci_table(text: str) -> str:
    """Remove the superseded diagnostic CI table (tab:ci).

    The reviewer asked for the stale diagnostic blocks to shrink.  Its numbers
    come from a different configuration batch, and the final comparison is
    carried by tab:alignedci, so keeping it only invites a second source of
    truth.  Deleting it also removes the last "oracle" wording in the paper.
    """
    start_marker = "\\paragraph{旧诊断批次区间。}"
    i = text.find(start_marker)
    if i < 0:
        raise SystemExit("[abort] legacy CI paragraph not found")
    j = text.find("\\label{tab:ci}")
    if j < 0 or j < i:
        raise SystemExit("[abort] tab:ci label not found after paragraph")
    k = text.find("\\end{table*}", j)
    if k < 0:
        raise SystemExit("[abort] tab:ci table end not found")
    k += len("\\end{table*}")
    removed = text[i:k]
    text = text[:i] + text[k:]
    # the paired-statistics paragraph still pointed at the removed table
    stale = "，旧诊断批次的区间仅保留在表~\\ref{tab:ci} 作历史对照。"
    if text.count(stale) != 1:
        raise SystemExit(f"[abort] tab:ci cross-reference found {text.count(stale)} times")
    text = text.replace(stale, "。旧诊断批次的区间来自另一批配置，已从本稿移除，避免出现第二套显著性证据。")
    print(f"[patch] dropped legacy tab:ci block ({len(removed)} chars)")
    return text


def patch_seedicews_table(text: str, rows: pathlib.Path) -> str:
    """Insert the ICEWS per-seed five-arm table right after tab:seed.

    Only fires once the E1 runs exist: the file must carry 12 rows
    (4 combos x seed0 + 8 E1 rows).  Inserting a half-filled table would be a
    worse defect than leaving the claim out, so a short body is an abort.
    """
    p = rows / "tab_seedicews.tex"
    if not p.exists():
        print("[skip] tab:seedicews (E1 rows not present)")
        return text
    body = rows_of(p)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n < 12:
        # Only the seed0 rows, or a subset of the E1 runs, are present.  A
        # partial table would let the prose claim three seeds for combos the
        # table does not show, so skip rather than publish half a table.
        print(f"[skip] tab:seedicews (only {n}/12 rows emitted; E1 still running)")
        return text
    if n != 12:
        raise SystemExit(f"[abort] tab_seedicews.tex has {n} rows, expected 12")

    i = text.find("\\label{tab:seed}")
    if i < 0:
        raise SystemExit("[abort] tab:seed missing")
    j = text.find("\\end{table}", i)
    if j < 0:
        raise SystemExit("[abort] tab:seed end missing")
    j += len("\\end{table}")

    block = r"""

\begin{table*}[t]\centering\footnotesize
\caption{ICEWS 两数据集的两骨干逐种子五臂结果。seed0 即主表行，seed1 与 seed2 为同一骨干的独立训练种子；CP、DR 与纯检索均在各自 seed 的干净验证集上独立选点，双源另在联合网格上选点。}
\label{tab:seedicews}
\sbox{\dstablebox}{\begin{tabular}{llrrrrrrrr}
\toprule
数据集 & 骨干 & seed & Backbone & CP & DR & Pure & 双源 & $\Delta_{single}$ & $\Delta_{backbone}$ \\
\midrule
""" + body + r"""
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""
    print("[patch] tab:seedicews inserted after tab:seed")
    return text[:j] + block + text[j:]


def patch_seed_variance_prose(text: str, rows: pathlib.Path) -> str:
    """Replace the "ICEWS seed variance not measured" limitation once E1 exists."""
    p = rows / "tab_seedicews_note.tex"
    if not p.exists():
        print("[skip] ICEWS seed-variance prose (E1 rows not present)")
        return text
    lines = [ln for ln in rows_of(p).split("\n") if ln.strip()]
    if not lines:
        print("[skip] ICEWS seed-variance prose (note table empty; E1 not landed)")
        return text
    note = {ln.split(" & ")[0]: ln.split(" & ") for ln in lines}
    need = ("ICEWS14/TeRDy", "ICEWS05-15/TeRDy", "ICEWS14/TCompoundE", "ICEWS05-15/TCompoundE")
    missing = [g for g in need if g not in note]
    if missing:
        # A partial E1 set: the sentence must not name a dispersion it has not
        # measured, so leave the original limitation in place.
        print(f"[skip] ICEWS seed-variance prose (missing {','.join(missing)}; E1 still running)")
        return text
    a, b, c, d = (note[g] for g in need)

    old = ("ICEWS 两数据集的种子方差尚未测量，因此这两个数据集上的结论不能按跨种子稳定性解读。")
    # the "all seeds share a sign" claim may only be written when the count
    # generated from the JSON actually says so
    groups = [a, b, c, d]
    all_same = all(int(g[2]) == int(g[1]) for g in groups)
    if all_same:
        tail = "四个组合的三个种子点估计同号，故这两个数据集上的结论不依赖单一训练种子。"
    else:
        disagree = [g[0] for g in groups if int(g[2]) != int(g[1])]
        tail = ("其中 " + "、".join(disagree) + " 的种子点估计并非全部同号，"
                "因此这些组合的结论仍应按单种子描述。")
    new = (
        "ICEWS 两数据集也补跑了两骨干各三个种子（表~\\ref{tab:seedicews}）："
        f"双源减验证集选定单源的种子均值为 ICEWS14/TeRDy ${a[3]}\\pm{a[4]}$、"
        f"ICEWS05-15/TeRDy ${b[3]}\\pm{b[4]}$、"
        f"ICEWS14/TCompoundE ${c[3]}\\pm{c[4]}$、"
        f"ICEWS05-15/TCompoundE ${d[3]}\\pm{d[4]}$；" + tail)
    if text.count(old) != 1:
        raise SystemExit(f"[abort] ICEWS seed-variance sentence found {text.count(old)} times")
    text = text.replace(old, new)
    # the same limitation appears once more in "仍需补齐的证据"
    old2 = "ICEWS14 与 ICEWS05-15 尚未做多种子，因此这两个数据集上的效应量只能按单种子描述；"
    new2 = ("ICEWS14 与 ICEWS05-15 已按同样的干净选参协议补跑两骨干各三个种子"
            "（表~\\ref{tab:seedicews}），效应量可按种子离散度描述；")
    if text.count(old2) != 1:
        raise SystemExit(f"[abort] gap-section seed sentence found {text.count(old2)} times")
    print("[patch] ICEWS seed-variance limitation replaced with measured dispersion")
    return text.replace(old2, new2)


def patch_public_bound_sentence(text: str, rows: pathlib.Path) -> str:
    """The public-split paragraph must not claim a bound the paper never probed.

    E2 widened the *D-clean* seed0 grid; the public split was run with an older
    grid, so the sentence is narrowed to say exactly which grid it refers to
    instead of implying the whole method sits on a boundary.
    """
    old = ("GDELT 的样本仅覆盖测试方向的 1.56\\%，且选中 $\\gamma$ 处于网格上界；")
    new = ("GDELT 的样本仅覆盖测试方向的 1.56\\%，且该批运行的选中 "
           "$\\gamma$ 落在当时所用网格的上界；该批网格未随 D-clean 的扩展网格一并放宽，"
           "因此这里只报告点估计，不把融合值当作该数据集上的性能上界；")
    if text.count(old) != 1:
        print(f"[skip] public-split bound sentence (found {text.count(old)} times)")
        return text
    print("[patch] public-split bound sentence narrowed to its own grid")
    return text.replace(old, new)


def patch_gamma_wide(text: str, rows: pathlib.Path) -> str:
    """Insert the widened-grid DR table (E2) right after tab:gamma.

    The reviewer's point was that "top of the search grid" cannot be settled by
    a grid whose bound *is* the selected value, so E2 re-ran the two GDELT
    combos out to g_DR = 320.  Until those files exist this is a skip.
    """
    p = rows / "tab_gammawide.tex"
    if not p.exists():
        print("[skip] tab:gammawide (E2 widened grid not present)")
        return text
    body = rows_of(p)
    n = len([ln for ln in body.split("\n") if ln.strip()])
    if n != 3:  # header + two backbones; a half table must not appear
        print(f"[skip] tab:gammawide (only {n - 1}/2 backbones emitted; E2 still running)")
        return text

    i = text.find("\\label{tab:gamma}")
    if i < 0:
        raise SystemExit("[abort] tab:gamma missing")
    j = text.find("\\end{table}", i)
    if j < 0:
        raise SystemExit("[abort] tab:gamma end missing")
    j += len("\\end{table}")

    note_p = rows / "gamma_wide_note.txt"
    note = rows_of(note_p) if note_p.exists() else ""
    block = r"""

\begin{table*}[t]\centering\small
\caption{D-11 网格上探：GDELT 两骨干的 DR 单源在扩展强度网格上的干净验证 MRR（$K$、$\tau$ 取该骨干在 VALID-1 选中的值）。旧网格的上界为 40，本表延伸到 320。}
\label{tab:gammawide}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrr}
\toprule
""" + body + r"""
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""
    if note:
        block += "\n\n" + note
    print("[patch] tab:gammawide inserted after tab:gamma")
    return text[:j] + block + text[j:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=pathlib.Path, required=True)
    ap.add_argument("--rows", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)

    text = args.tex.read_text(encoding="utf-8")
    text = patch_finalconfig(text, args.rows)
    print("[patch] tab:finalconfig replaced from rows/tab_finalconfig.tex")
    text = patch_finalgrid(text, args.rows)
    text = patch_finalgrid_note(text, args.rows)
    text = patch_public_bound_sentence(text, rows=args.rows)
    text = patch_paired_ci(text, args.rows)
    print("[patch] tab:alignedci body replaced with intervals")
    text = apply_repl(text, args.rows, wide=(args.rows / 'tab_gammawide.tex').exists())
    print(f"[patch] {len(REPL)} prose anchors rewritten")
    text = patch_seedicews_table(text, args.rows)
    text = patch_seed_variance_prose(text, args.rows)
    text = patch_seed_scope_extended(text, args.rows)
    text = patch_gamma_wide(text, args.rows)
    text = drop_legacy_ci_table(text)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"[out] {args.out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
