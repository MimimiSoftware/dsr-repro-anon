# -*- coding: utf-8 -*-
"""v17: strengthen the provenance table so every diagnostic row is traceable.

Reviewer W1 asked for row-level run ID, checkpoint, full configuration, filter
table, query set and cache for the diagnostic tables, plus an explicit statement
that the tie-rule sensitivity now refers to the main configuration (and that the
numbers were recomputed rather than merely adjusted).

This script rewrites (a) the appendix prose that introduces the provenance table
and (b) the table itself into a two-panel layout built from
results/local/review/provenance.csv.  It edits work/v12_base.tex inside the
delivered source package, then build_v13.py regenerates v13/main.tex.

Usage:
    python scripts/patch_v17_provenance.py [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(r"C:\Users\Anonymous\Documents\ChatGPT\RDS\outputs\DSR_v13_双栏附录源码与数据")
BASE = PKG / "work" / "v12_base.tex"

# short labels for the "table" column
TBL = {"表 6": "6, 9", "表 14 / 15": "14, 15"}

# cache code per rebuilt cache file (tables 14/15)
CACHE_CODE = {
    "work/tie14_TeRDy_nb.npz": "R1",
    "work/tie14_TCE_nb.npz": "R2",
    "work/tie515_TeRDy_nb.npz": "R3",
    "work/tie515_TCE_nb.npz": "R4",
    "work/tie_gpub_TeRDy_nb.npz": "R5",
}


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def fnum(x: str) -> str:
    if not x:
        return "--"
    try:
        v = float(x)
    except ValueError:
        return esc(x)
    return f"{v:g}"


def load_rows():
    with (ROOT / "results/local/review/provenance.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def norm_combo(combo: str) -> str:
    # "GDELT (D-clean) / TeRDy" -> "GDELT（D-clean）/ TeRDy"
    return combo.replace(" (", "（").replace(") /", "）/ ").replace("GDELT（D-clean）/", "GDELT（D-clean）/").replace("GDELT（public）/", "GDELT（公开）/").replace(" / ", " / ")


def panel_a(rows):
    out = []
    for r in rows:
        tbl = TBL.get(r["table"], esc(r["table"]))
        seed = r"$0$--$2$" if r["table"] == "表 6" else r"$0$"
        run = esc(r["run_id"])
        if r["table"] == "表 6":
            run = run.replace(r"\_seed0", r"\_seed\{0,1,2\}")
        sha = r["ckpt_sha256"][:12]
        ep = r["best_epoch"] if r["best_epoch"] else "--"
        fsha = (r["filter_sha256"] or "")[:12]
        qs = f"双向, {r['q_stride']}"
        n = f"{int(r['n']):,}"
        if r["table"] == "表 6" and r["combo"].startswith("GDELT"):
            n = "504,718$^{\\dagger}$ / 31,546"
        out.append(
            f"{tbl} & {esc(r['combo'])} & {seed} & \\texttt{{{run}}} & \\texttt{{{sha}}} & {ep} "
            f"& \\texttt{{{fsha}}} & {qs} & {n} \\\\"
        )
    return "\n".join(out)


def panel_b(rows):
    out = []
    for r in rows:
        tbl = TBL.get(r["table"], esc(r["table"]))
        joint = f"${r['k']},{r['tau']},{fnum(r['g_cp'])},{fnum(r['g_dr'])}$"
        pure = f"${r['pure_k']},{r['pure_tau']}$" if r["pure_k"] else "--"  # noqa: E501
        cpb = f"${float(r['cp_tau']):g},{float(r['cp_beta']):g}$"
        cache = r["cache_id"]
        if r["cache_id"] == "R":
            cache = CACHE_CODE.get(r["cache_file"], "R")
        out.append(
            f"{tbl} & {esc(r['combo'])} & {r['rank']} & {joint} & {pure} & {cpb} "
            f"& {r['cp_mode']}/{r['cp_norm']} & {r['eps']} & {cache} \\\\"
        )
    return "\n".join(out)


def build_table(rows) -> str:
    a6 = [r for r in rows if r["table"] == "表 6"]
    a14 = [r for r in rows if r["table"] == "表 14 / 15"]
    mid = "\\midrule\n"
    pa = panel_a(a6) + "\n" + mid + panel_a(a14)
    pb = panel_b(a6) + "\n" + mid + panel_b(a14)
    return rf"""\begin{{table*}}[!t]
\centering\scriptsize
\caption{{诊断表的逐行溯源。面板 (a) 给出运行身份与评测集合：run ID 指 \texttt{{runs/}} 下的检查点目录，ckpt 为该检查点的 SHA-256 前 12 位（无 \texttt{{best.json}} 的历史 run 由 \texttt{{best.pt}} 直接计算），过滤表列给出 \texttt{{test\_filter.pickle}} 的 SHA-256 前 12 位，查询集为双向前向与逆向拼接、其后数字为抽样步长 $q$。面板 (b) 给出完整配置：$r$ 为张量秩，联合配置按 $(K,\tau,\gamma_{{CP}},\gamma_{{DR}})$ 给出，纯检索列给出该组合在 VALID-1 上独立选定的 $(K,\tau)$，$(\tau_{{CP}},\beta)$ 为 CP 先验的时间核与关系加成，$\varepsilon$ 为对数证据的下截断，缓存列 C 表示随同批检查点构建、R1--R5 表示本次重建（文件名与 SHA-256 见表注）。表 6 的 ICEWS 四行 TEST 列取自表 9 的 seed0 单元，GDELT 两行的 TEST 列在 D-clean 全量 504,718 个方向上重跑（$^\dagger$），故 $n$ 列同时给出两个规模。逐行的全部字段（含过滤表与缓存文件的完整 SHA-256、以及邻居缓存重建命令）见 \texttt{{data/provenance.csv}}。}}
\label{{tab:provenance}}
\setlength{{\tabcolsep}}{{3pt}}

\textbf{{(a) 运行身份与评测集合}}\par\vspace{{3pt}}
\sbox{{\dstablebox}}{{\begin{{tabular}}{{llrlrrlrr}}
\toprule
诊表 & 组合 & seed & run ID & ckpt SHA-256 & ep & 过滤表 SHA-256 & 查询集 & $n$ \\
\midrule
{pa}
\bottomrule
\end{{tabular}}}}
\ifdim\wd\dstablebox>\textwidth\resizebox{{\textwidth}}{{!}}{{\usebox{{\dstablebox}}}}\else\usebox{{\dstablebox}}\fi

\par\vspace{{6pt}}\textbf{{(b) 完整配置与邻居缓存}}\par\vspace{{3pt}}
\sbox{{\dstablebox}}{{\begin{{tabular}}{{llrlrllll}}
\toprule
诊表 & 组合 & $r$ & 联合 $(K,\tau,\gamma_{{CP}},\gamma_{{DR}})$ & 纯检索 $(K,\tau)$ & $(\tau_{{CP}},\beta)$ & 归一 & $\varepsilon$ & 缓存 \\
\midrule
{pb}
\bottomrule
\end{{tabular}}}}
\ifdim\wd\dstablebox>\textwidth\resizebox{{\textwidth}}{{!}}{{\usebox{{\dstablebox}}}}\else\usebox{{\dstablebox}}\fi

\par\vspace{{4pt}}{{\footnotesize
C：随表 9 批次检查点构建的邻居缓存（$K$ 与 $q$ 见面板 (b)），未单独归档，可由同表所列 run ID 与 $K$ 用
\texttt{{dense\_knn\_gpu.py --stop\_after\_cache}} 逐位重建。\\
R1 \texttt{{work/tie14\_TeRDy\_nb.npz}}（SHA-256 \texttt{{{CACHE_SHA['R1']}}}），
R2 \texttt{{work/tie14\_TCE\_nb.npz}}（\texttt{{{CACHE_SHA['R2']}}}），
R3 \texttt{{work/tie515\_TeRDy\_nb.npz}}（\texttt{{{CACHE_SHA['R3']}}}），
R4 \texttt{{work/tie515\_TCE\_nb.npz}}（\texttt{{{CACHE_SHA['R4']}}}），
R5 \texttt{{work/tie\_gpub\_TeRDy\_nb.npz}}（\texttt{{{CACHE_SHA['R5']}}}）。
}}
\end{{table*}}"""


PROSE_OLD_START = r"\subsection{诊断表的检查点与配置溯源}"
PROSE_NEW = r"""\subsection{诊断表的检查点与配置溯源}
本节把各诊断表逐行对应的检查点、张量秩、完整配置、过滤表、查询集规模与邻居缓存集中列出（表~\ref{tab:provenance}），使任何一行都能被独立重建；机器可读的同一份清单（含全部哈希与缓存重建命令）随材料发布为 \texttt{data/provenance.csv}。

表~\ref{tab:tie} 与表~\ref{tab:interp} 的早期版本引用的是另一套骨干检查点（\texttt{knn\_method} 批次）上构建的邻居缓存，其骨干 MRR 与表~\ref{tab:clean} 相差 $6.7\times10^{-4}$（ICEWS14/TeRDy）与 $-8.5\times10^{-4}$（ICEWS14/TCompoundE），因此两张表的数字与主表在第三位小数上不一致。该批次属独立批次，与表~\ref{tab:clean} 并非同一次评测，本版已停止使用其数字。本版的表~\ref{tab:tie} 与表~\ref{tab:interp} 不是把数字对齐到主表，而是按主表配置重新计算：并列规则由 \texttt{scripts/tie\_rules.py} 直接从分数按乐观、平均、悲观三种计并列方式重算，概率插值对照由 \texttt{scripts/form\_compare\_main.py} 在同一邻居库、同一过滤表上重跑，输入均为表~\ref{tab:clean} 所用检查点（面板 (a) 的 run ID 与 ckpt SHA-256）。重算的逐行结果保存在 \texttt{data/review2/}（\texttt{tie\_main\_*.json}、\texttt{form\_main\_*.json}、\texttt{zero\_*.json}）。

由此，并列规则的敏感性检验确实作用在最终主配置上：表~\ref{tab:tie} 的联合双源列与表~\ref{tab:clean} 的 seed0 值逐位相同（0.6511、0.6456、0.7038、0.6944），说明三规则只改变纯检索排序、不改变融合结果。纯检索列改用表~\ref{tab:clean} 独立选定的 $(K,\tau)$，与联合臂同一 $\tau$ 的口径（ICEWS14/TeRDy 为 0.6256）在表注中单列，两者不再混用。重算的双源 MRR 与逐查询排名归档相差 $2.8\times10^{-5}$（17,926 条查询中 43 条相差 1 名），来源是重建缓存时余弦相似度的分块边界，不影响四位小数。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rows = load_rows()
    assert len(rows) == 11, f"expected 11 provenance rows, got {len(rows)}"

    sha_cache = json.loads((ROOT / "results/local/review/_nb_sha_cache.json").read_text(encoding="utf-8"))
    sha_cache = {k.replace("\\", "/"): v for k, v in sha_cache.items()}
    global CACHE_SHA
    CACHE_SHA = {CACHE_CODE[k]: v[:12] for k, v in sha_cache.items() if k in CACHE_CODE}
    assert set(CACHE_SHA) == {"R1", "R2", "R3", "R4", "R5"}, CACHE_SHA

    text = BASE.read_text(encoding="utf-8")

    # 1) replace the whole provenance float (from \begin{table*} containing the
    #    label to its matching \end{table*})
    label = r"\label{tab:provenance}"
    li = text.find(label)
    assert li > 0, "provenance label not found"
    b0 = text.rfind(r"\begin{table*}", 0, li)
    assert b0 > 0, "table* start not found"
    e0 = text.find(r"\end{table*}", li)
    assert e0 > 0, "table* end not found"
    e0 += len(r"\end{table*}")
    new_table = build_table(rows)
    text = text[:b0] + new_table + text[e0:]

    # 2) replace the prose paragraph block that introduces the table
    ps = text.find(PROSE_OLD_START)
    assert ps > 0, "provenance subsection heading not found"
    pe = text.find(r"\begin{table*}", ps)
    assert pe > ps, "table* after heading not found"
    text = text[:ps] + PROSE_NEW + "\n" + text[pe:]

    # 4) table 6 and table 9 captions already point here; keep as is.

    if a.dry_run:
        print(f"[dry-run] text {len(BASE.read_text(encoding='utf-8'))} -> {len(text)} chars")
        return

    bak = BASE.with_suffix(".tex.bak_v16")
    if not bak.exists():
        bak.write_text(BASE.read_text(encoding="utf-8"), encoding="utf-8")
    BASE.write_text(text, encoding="utf-8")
    print(f"[ok] {BASE} {len(text)} chars; backup {bak.name}")


if __name__ == "__main__":
    main()
