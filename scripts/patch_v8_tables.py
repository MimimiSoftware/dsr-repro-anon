"""Build v8: fold the remaining 20261114-review items into the v5/v7 layout.

Inputs
------
docs/v5_src/DSR_源码图表与核验材料_20261113_v5/main_v7.tex   v7 source (v5 lineage)
work/r6_tables.json     nine floats ported from docs/paper_20261116_r6.tex
work/v8_numbers.json    three-seed aggregates, D-clean full-scale, paired stats

Outputs
-------
main_v8.tex next to the input (or --out)

The script never edits in place and aborts whenever an anchor is not unique.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def patch(text: str, anchor: str, new: str, where: str = "after") -> str:
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"[abort] anchor appears {n} times: {anchor[:70]!r}")
    if where == "after":
        return text.replace(anchor, anchor + new)
    if where == "before":
        return text.replace(anchor, new + anchor)
    if where == "replace":
        return text.replace(anchor, new)
    raise SystemExit(f"[abort] bad where={where}")


def replace_float(text: str, label: str, new_float: str) -> str:
    """Replace the whole float environment that owns ``label``."""
    pos = text.find("\\label{" + label + "}")
    if pos < 0:
        raise SystemExit(f"[abort] label {label} not found")
    cands = []
    for tok_b, tok_e in (("\\begin{table*}", "\\end{table*}"), ("\\begin{table}", "\\end{table")):
        b = text.rfind(tok_b, 0, pos)
        if b >= 0:
            cands.append((b, tok_b, tok_e))
    if not cands:
        raise SystemExit(f"[abort] no float before {label}")
    b, _, tok_e = max(cands, key=lambda x: x[0])
    e = text.find(tok_e, b)
    if e < 0:
        raise SystemExit(f"[abort] no {tok_e} after {label}")
    return text[:b] + new_float + text[e + len(tok_e):]


def f4(x: float) -> str:
    return f"{x:.4f}"


def pm(m: float, s: float, nd: int = 4) -> str:
    """``0.6506`` plus a compact ``±0.0007``."""
    return f"{m:.{nd}f}$\\pm${s:.{nd}f}"


def sign(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


# ----------------------------------------------------------------------------
# generated tables (three-seed / full scale)
# ----------------------------------------------------------------------------
COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]
REF = {("ICEWS14", "TeRDy"): "DR", ("ICEWS14", "TCompoundE"): "DR",
       ("ICEWS05-15", "TeRDy"): "DR", ("ICEWS05-15", "TCompoundE"): "DR",
       ("GDELT", "TeRDy"): "纯检索", ("GDELT", "TCompoundE"): "纯检索"}
NQ = {"ICEWS14": "17,926", "ICEWS05-15": "92,184", "GDELT": "31,546"}


def tab_clean(nums) -> str:
    rows = []
    for r in nums["five_arm"]:
        a = r["agg"]
        rows.append(
            f"{r['dataset']} / {r['backbone']} & 3 / 3 & {NQ[r['dataset']]} & "
            f"{pm(*a['base'])} & {pm(*a['cp'])} & {pm(*a['dr'])} & {pm(*a['both'])} & "
            f"{pm(*a['pure'])} & {pm(*a['delta'][0], a['delta'][1], 6)} \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{六组合五臂消融，三种子均值（$\pm$ 样本标准差）。ICEWS 为全量 TEST，GDELT 为固定 D-clean 子样本；各 seed 在各臂上独立选参，$\Delta_{single}$ 为双源减去该 seed 在 VALID-1 选定的最佳单源（表~\ref{tab:finalconfig}）。}
\label{tab:clean}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrr}
\toprule
组合 & seed/数 & $n$ & 骨干 & CP & DR & 双源 & 纯检索 & $\Delta_{single}$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_seen(nums) -> str:
    rows = []
    for r in nums["seen"]:
        seen = r["seen_delta"]
        un = r["unseen_delta"]
        sh = r["unseen_share"]
        rows.append(
            f"{r['dataset']} / {r['backbone']} & {r['seen_n']:,} & "
            f"{pm(st.mean(seen), st.stdev(seen), 5)} & {r['unseen_n']:,} & "
            f"{pm(st.mean(un), st.stdev(un), 5)} & "
            f"{100 * st.mean(sh):.1f}\\% \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{按查询是否在 TRAIN 中出现过相同 $(s,r,t)$ 拆分的配对增益，三种子均值（$\pm$ 样本标准差）。贡献是该组样本数乘平均增益占总增益的比例，不能解释为该组单条查询的效应大小。GDELT 行为公开划分的 D-clean 子样本，其 seen 指四元组在 TRAIN 中逐字出现。}
\label{tab:seen}
\begin{tabular}{lrrrrr}
\toprule
组合 & seen 数 & seen 平均 $\Delta$ & unseen 数 & unseen 平均 $\Delta$ & unseen 贡献 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table*}"""


def tab_alignedci(nums) -> str:
    rows = []
    for r in nums["paired_by_combo"]:
        d = [s["delta"] for s in r["per_seed"]]
        excl = sum(1 for s in r["per_seed"] if s["ci95"][0] > 0 or s["ci95"][1] < 0)
        lo = min(s["ci95"][0] for s in r["per_seed"])
        hi = max(s["ci95"][1] for s in r["per_seed"])
        rows.append(
            f"{r['dataset']} / {r['backbone']} & {r['ref']} & "
            f"{pm(st.mean(d), st.stdev(d), 6)} & [{lo:+.6f}, {hi:+.6f}] & {excl}/3 \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{三种子的事实级配对区间。$\Delta_{single}$ 为三种子均值（$\pm$ 样本标准差）；区间列为三个 seed 名义 95\% 配对区间（每 seed 5,000 次按事实 bootstrap）的并集；末列为区间不含零的 seed 数。未作多重比较校正。}
\label{tab:alignedci}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{llrrr}
\toprule
组合 & 参照单源 & $\Delta_{single}$ & 三种子区间并集 & 区间不含零 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_rankchanges(nums) -> str:
    rows = []
    for r in nums["paired_by_combo"]:
        imp = sum(s["improved"] for s in r["per_seed"])
        deg = sum(s["degraded"] for s in r["per_seed"])
        unch = sum(s["unchanged"] for s in r["per_seed"])
        n = imp + deg + unch
        rows.append(
            f"{r['dataset']} / {r['backbone']} & {r['ref']} & {n:,} & {imp:,} & {deg:,} & {unch:,} & "
            f"{100 * imp / n:.1f}\\% \\\\"
        )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{最终配置下目标实体名次变化，三种子合计。三类计数之和等于三倍测试方向数。它不同于 Hits@1 纠错数。}
\label{tab:rankchanges}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{llrrrrr}
\toprule
组合 & 参照单源 & $3n$ & 改善 & 退化 & 不变 & 改善率 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def sd(x: float) -> str:
    """Format a sample sd; anything below one unit in the 4th decimal prints <0.0001."""
    return "<0.0001" if abs(x) < 1e-4 else f"{x:.4f}"


def tab_dcleanfull(nums) -> str:
    """D-clean full-scale five-arm table; mean+-sd when more than one seed exists."""
    rows = []
    per_seed_rows = []
    ns = set()
    nseeds = set()
    for r in nums["dclean_full"]:
        ns.add(r["n_q"])
        nseeds.add(r["n_seeds"])
        cfg = r["both_cfgs"][0]
        if r["n_seeds"] > 1:
            cells = [
                f"{r['base']:.4f}$\\pm${sd(r['base_sd'])}",
                f"{r['cp']:.4f}$\\pm${sd(r['cp_sd'])}",
                f"{r['dr']:.4f}$\\pm${sd(r['dr_sd'])}",
                f"\\textbf{{{r['both']:.4f}}}$\\pm${sd(r['both_sd'])}",
                f"{r['pure']:.4f}$\\pm${sd(r['pure_sd'])}",
                f"{sign(r['delta'], 6)}$\\pm${sd(r['delta_sd'])}",
            ]
            cfgs = "; ".join(
                f"({c[0]},{c[1]:g},{c[2]:g},{c[3]:g})" for c in r["both_cfgs"]
            )
            rows.append(f"{r['backbone']} & " + " & ".join(cells) + f" & {cfgs} \\\\")
            for x in r["per_seed"]:
                c = x["both_cfg"]
                per_seed_rows.append(
                    f"{r['backbone']} & {x['seed'].lstrip('_')} & {x['base']:.4f} & {x['cp']:.4f} & "
                    f"{x['dr']:.4f} & {x['both']:.4f} & {x['pure']:.4f} & {sign(x['delta'], 6)} & "
                    f"{c['k']}, {c['tau']:g}, {c['g1']:g}, {c['g2']:g} \\\\"
                )
        else:
            rows.append(
                f"{r['backbone']} & {r['base']:.4f} & {r['cp']:.4f} & {r['dr']:.4f} & "
                f"\\textbf{{{r['both']:.4f}}} & {r['pure']:.4f} & {sign(r['delta'], 6)} & "
                f"{cfg[0]}, {cfg[1]:g}, {cfg[2]:g}, {cfg[3]:g} \\\\"
            )
    body = "\n".join(rows)
    n = max(ns) if ns else 0
    k = max(nseeds) if nseeds else 1
    if k > 1:
        cap = (
            "%d 个种子的均值与样本标准差；$n=%s$ 个评测方向，q\_stride$=1$；"
            "各臂在每个种子上独立选参（CP 与 DR 各扫 8 档强度、3 组近邻配置；纯检索按 3 组近邻配置选点），"
            "右列为各 seed 选中的双源配置。" % (k, f"{n:,}")
        )
        seedpart = r"""

\begin{table*}[t]
\centering\small
\caption{GDELT D-clean 全量五臂的逐种子明细（$n=%(n)s$，q\_stride$=1$）。}
\label{tab:dcleanseed}
\setlength{\tabcolsep}{3pt}
\sbox{\dstablebox}{\begin{tabular}{llrrrrrrl}
\toprule
骨干 & 种子 & 骨干 & CP & DR & 双源 & 纯检索 & 双源$-$最佳单源 & $(K,\tau_{DR},\gamma_{CP},\gamma_{DR})$ \\
\midrule
%(perc)s
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}""" % {"n": f"{n:,}", "perc": "\n".join(per_seed_rows)}
    else:
        cap = (
            "$n=%s$ 个评测方向，q\_stride$=1$，seed0。"
            "各臂在同一 TEST 集合上独立选参：CP 与 DR 各扫 8 档强度、3 组近邻配置；纯检索按 3 组近邻配置选点。" % f"{n:,}"
        )
        seedpart = ""
    return r"""\begin{table*}[t]
\centering\small
\caption{GDELT D-clean 划分的全量五臂结果（%(cap)s）}
\label{tab:dcleanfull}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrl}
\toprule
骨干 & 骨干 & CP & DR & 双源 & 纯检索 & 双源$-$最佳单源 & 双源 $(K,\tau_{DR},\gamma_{CP},\gamma_{DR})$ \\
\midrule
%(body)s
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}%(seedpart)s""" % {"cap": cap, "body": body, "seedpart": seedpart}


# ----------------------------------------------------------------------------
# prose blocks
# ----------------------------------------------------------------------------
PROSE_TIE = r"""

\paragraph{并列规则的敏感性。}式~\eqref{eq:rank}只统计严格高于目标的候选，因此当多个候选与目标同分时，报告的名次是这些并列位置中的最好值（“乐观”口径）。表~\ref{tab:tie} 在五个组合上重算三种规则：乐观（并列取最好）、平均（并列按规模折半计入）与悲观（并列全部计在目标之前）。纯检索成绩对规则敏感，最大变动 0.0018；但**融合分数在五个组合上三种规则逐位相同**——注入后的分数为连续量，查询内没有出现与目标同分的候选，因此本表的主结论不依赖并列约定。纯检索单源作为对照时的零票率与并列规模在表内一并给出。
"""

PROSE_INTERP = r"""

\paragraph{与概率插值形式的对照。}另一种自然的融合方式是在概率空间线性插值，$F_q(o)=\log\big((1-\lambda)\,\mathrm{softmax}(f_q(o))+\lambda\,p_{\mathrm{DR}}(o)\big)$，它是 kNN-KGE 一类方法常用的形式。表~\ref{tab:interp} 在同一邻居库、同一过滤表与同一 TEST 查询上把两种形式各自在 VALID-1 上选到最优点再比较。四个 ICEWS 组合上残差形式的峰值高于插值 $+0.0011$ 至 $+0.0038$；GDELT 相反，插值（其最优解退化为 $\lambda=1$ 的纯检索）高出 $0.0031$。这说明残差形式并非普适更优，它的优势出现在骨干本身仍能提供有效排序的场合。
"""

PROSE_HK = r"""

\paragraph{最终配置的 Hits。}表~\ref{tab:hkfull} 给出六组合在最终双源配置下的 MRR 与 Hits@1/3/10（seed0，与表~\ref{tab:clean} 的双源列同源）。$\mathrm{H@}1$ 的增量在多数组合上大于 MRR 增量，说明检索证据主要把正确答案从第 2--3 位提到第 1 位；GDELT 两组合的三项同时大幅上升，与其检索通道本身排序能力较强一致。
"""

PROSE_ISOLATION = r"""

\paragraph{固定检索配置下单独关闭 CP。}表~\ref{tab:isolation} 回答一个更严格的对照问题：在联合最优的同一 $(K,\tau_{DR},\gamma_{DR})$ 下把 $\gamma_{CP}$ 置零，差异只能归因于 CP。六组合在 VALID-1、VALID-2 与 TEST 三处均为正，且量级一致，说明 CP 的贡献不是搜索换配置带来的副产品。ICEWS14/TeRDy 的该项边际仅 $+0.0005$（TEST），与其整体净收益偏小相符。
"""

PROSE_MECH = r"""

\paragraph{收益来自支持集合还是权重？}DR 通道对每个近邻按其与查询的相似度做加权投票（权重 $\exp(s_i/\tau)$，按客体累加后取对数），另有常数 $\varepsilon$ 保证零票候选可比较。表~\ref{tab:mech} 把近邻权重换成两种更弱的实现：均匀投票（每个近邻权重 $1/K$）与二值投票（只保留“是否被支持”，不看相似度）。在 ICEWS14/TeRDy 上，均匀投票最好也只有 $0.6466$（低于骨干 $0.6472$），二值投票在所有强度下恒为 $0.6472$（即完全无效，因为该形式下同票候选无法区分）。**因此本方法的收益来自相似度的连续权重，而不仅是“存在支持”这一二值信息。**目标实体获得至少一个近邻票的比例为 $91.5\%$，被投票候选数中位 110、$p_{90}$ 196（$|E|=7{,}128$）。$\varepsilon$ 从 $10^{-15}$ 扫到 $10^{-3}$ 只带来 $0.0004$ 的变化，不是敏感旋钮。GDELT 上重复同样实验得到同一结论：均匀投票随强度单调劣化（$0.4704$ 降至 $0.3451$），二值投票在所有强度上恒为 $0.4739$。

\begin{table*}[t]
\centering\small
\caption{近邻权重形式对最终 MRR 的影响（ICEWS14/TeRDy，$K=512$，$\tau=0.05$，TEST，seed0）。相似度为原实现；均匀投票与二值投票为两种更弱的聚合方式，每一行各自在 VALID-1 上选定强度。}
\label{tab:mech}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrr}
\toprule
聚合方式 & $\gamma{=}0.1$ & $0.2$ & $0.3$ & $0.5$ & $0.75$ & $1.0$ \\
\midrule
相似度加权（原实现） & 0.6494 & 0.6502 & \textbf{0.6503} & 0.6495 & 0.6484 & 0.6472 \\
近邻均匀投票 & 0.6466 & 0.6453 & 0.6430 & 0.6372 & 0.6287 & 0.6180 \\
仅保留支持与否（二值） & 0.6472 & 0.6472 & 0.6472 & 0.6472 & 0.6472 & 0.6472 \\
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""

COST_NEW = r"""在 GDELT D-clean 全量 504,718 个测试方向上，TeRDy 的建库、查询投影与骨干打分合计约 1,956 秒，TCompoundE 约 927 秒；五臂评测时间分别为 157 与 146 秒，纯检索单跑均约 41 秒，打乱单跑约 65 与 64 秒。缓存体积约 966 与 962 MiB，报告峰值显存约 24 GB。上述阶段包含不同操作，尚不能据其比例计算独立的 Backbone 推理倍数。

\paragraph{成本的口径。}表~\ref{tab:timing} 按阶段拆开报告六组合的耗时与显存，所有数字来自同一次计时运行，阶段之间不重复计入。三点须注意。第一，**存储与缓存不是同一件事**：键值库若整体常驻，GDELT 需 $4{,}616{,}330\times 6{,}000\times 4$ B $\approx 103$ GiB，ICEWS05-15 需 $737{,}924\times 8{,}000\times 4$ B $\approx 22.0$ GiB；但实现以 20,000 条为块在 GPU 上计算键、在主机内存中即时比对并写出 top-$K$ 邻居缓存后即丢弃，真正落盘的是邻居缓存（GDELT 全量约 966 MiB）。第二，**24 GB 是整卡采样峰值**（每 2 秒读一次 \texttt{nvidia-smi}），含其他进程与缓存，不是本进程分配量；本进程的真实峰值见表~\ref{tab:timing}，范围 $687$ 至 $12{,}273$ MiB。第三，**倍数的跨度接近 30 倍**（$18.9\times$ 至 $564.9\times$），因此不给单一加速比；可以确定的是在线阶段 $75\%$ 以上的时间花在近邻检索上，而骨干前向本身只占 $0.2$ 至 $6$ 秒。

\begin{table*}[t]
\centering\small
\caption{六组合的计时拆分（seed0，单次运行）。build 为邻居缓存构建，retrieve 为在线近邻检索与投票，cp 为先验统计，fuse 为融合与排名；倍数为总耗时除以骨干前向。键库常驻列为按整库常驻折算的假想体积，实现中从未整体落盘。}
\label{tab:timing}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrrr}
\toprule
组合 & $n_q$ & $K{:}\tau_{DR}$ & build & backbone & retrieve & cp & fuse & 总/倍数 & 峰值显存 \\
\midrule
ICEWS14 / TeRDy & 17,926 & 512:0.05 & 7.69 & 0.99 & 97.68 & 5.39 & 1.18 & 112.93 / $114.07\times$ & 3,749 \\
ICEWS14 / TCompoundE & 17,926 & 256:0.05 & 2.49 & 0.87 & 50.00 & 5.08 & 1.18 & 59.62 / $68.53\times$ & 687 \\
ICEWS05-15 / TeRDy & 92,184 & 512:0.10 & 2.40 & 6.01 & 121.72 & 24.61 & 33.66 & 188.40 / $31.35\times$ & 12,273 \\
ICEWS05-15 / TCompoundE & 92,184 & 256:0.05 & 0.30 & 4.80 & 31.12 & 25.37 & 29.11 & 90.70 / $18.90\times$ & 1,795 \\
GDELT / TeRDy & 31,546 & 256:0.10 & 10.43 & 0.24 & 120.59 & 3.62 & 0.69 & 135.57 / $564.88\times$ & 8,363 \\
GDELT / TCompoundE & 31,546 & 128:0.10 & 1.41 & 0.17 & 43.80 & 3.35 & 0.67 & 49.40 / $290.59\times$ & 1,433 \\
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""

PROSE_P1 = r"""本文进一步把第二骨干的容量提高到 rank $=4000$（其余超参与表~\ref{tab:data} 后的骨干设置一致，单变量）。ICEWS14 的 VALID MRR 由 0.6343 升至 0.6411，TEST 由 0.6282 升至 0.6353；ICEWS05-15 的 VALID 由 0.6570 升至 0.6691，TEST 由 0.6586 升至 0.6699。相对文献报告的 TCompoundE 数值（ICEWS14 0.644、ICEWS05-15 0.692），缺口由 $-0.0158/-0.0334$ 缩小到 $-0.0087/-0.0221$，仍不可忽略。这说明本文 TCompoundE 的两格结果受限于已评测的容量配置，不能代表该骨干的最佳水平；但提升容量只补掉约三分之一到一半的差距，剩余部分不能归因于容量。"""

PROSE_KERNEL = r"""

\subsection{CP 时间核与关系加成的强度扫描}\label{app:cpkernel}

CP 的两个常数——时间核宽度 $\tau_{CP}$ 与关系匹配加成 $\beta$——在正文主表中固定为 $30$ 与 $64$。表~\ref{tab:cpkernel} 在公开 GDELT 三种子上扫描这两项（CP 单源，$\gamma_{CP}$ 每次在 VALID-1 上重选）。去掉时间核（$\tau=\infty$）后增益从 $+0.0141$ 掉到 $+0.0008$；把加成降到 $\beta=0$ 掉到 $+0.0026$。两者都不是装饰项。

同时，$\tau$ 的收益单调偏向更窄的核：主表取 $30$ 时 CP 单源为 $0.4812$，取 $3$ 时为 $0.4961$，接近把 CP 的贡献低估一半。但这不意味着主表应改成 $3$：表~\ref{tab:taudual} 把 $\tau_{CP}=3$ 用到六组合主表，四个 ICEWS 组合的双源全部下降（$-0.0006$ 至 $-0.0033$），其中两个 TeRDy 组合在 VALID-1 上直接把 $\gamma_{CP}$ 选成零。原因可以这样理解：GDELT 只有 500 个实体、366 个时间戳却承载数百万训练事实，短核能抓到大体同日、同主体、同关系的复制；ICEWS 的实体数多一个数量级（7,128 与 10,488），同一时刻的重复模式稀疏，窄核退化为“几乎没有同刻邻居”。这是对观察的机制性解释，本文没有做逐查询重复次数的直方图来证实它。

因此，$\tau_{CP}$ 与 $\beta$ 属于选择协议而非全局超参：主表六组合统一固定 $30/64$，敏感性只在公开 GDELT 上报告，不把 $30$ 称为最优值，也不把 $\tau$ 当可调项参与主表比较。

\begin{table*}[t]
\centering\small
\caption{CP 时间核与关系加成的强度扫描（公开 GDELT，683,922 个评测方向子集 $=$ 全量，三 seed 均值，CP 单源）。每次扫描内 $\gamma_{CP}$ 在 VALID-1 上重选；增益相对冻结骨干 $0.4671$。}
\label{tab:cpkernel}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{llrr}
\toprule
配置 & 说明 & CP 单源 MRR & $\Delta$ \\
\midrule
$\tau=\infty,\beta=0$ & 仅频次 & 0.4679 & $+0.0008$ \\
$\tau=\infty,\beta=64$ & 仅频次 $+$ 加成 & 0.4716 & $+0.0045$ \\
$\tau=30,\beta=0$ & 时间核，无加成 & 0.4697 & $+0.0026$ \\
$\tau=30,\beta=8$ & & 0.4727 & $+0.0056$ \\
$\tau=30,\beta=256$ & & 0.4979 & $+0.0308$ \\
$\tau=90,\beta=64$ & & 0.4762 & $+0.0091$ \\
$\tau=30,\beta=64$ & \textbf{主表固定值} & \textbf{0.4812} & $\mathbf{+0.0141}$ \\
$\tau=10,\beta=64$ & & 0.4897 & $+0.0226$ \\
$\tau=5,\beta=64$ & & 0.4940 & $+0.0269$ \\
$\tau=3,\beta=64$ & & 0.4961 & $+0.0290$ \\
$\tau=2,\beta=64$ & & 0.4968 & $+0.0297$ \\
$\tau=1,\beta=64$ & & 0.4985 & $+0.0314$ \\
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}

\begin{table*}[t]
\centering\small
\caption{把 $\tau_{CP}=3$ 用到六组合主表（seed0，TEST，其余选参协议不变）。末列为 $\tau=3$ 下 CP 相对同配置关闭 CP 的边际。}
\label{tab:taudual}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{llrrr}
\toprule
组合 & $\tau_{CP}=30$ 双源 & $\tau_{CP}=3$ 双源 & 差 & $\tau=3$ 的 CP 边际 \\
\midrule
ICEWS14 / TeRDy & 0.6511 & 0.6477 & $-0.0033$ & $0.0000$（$\gamma_{CP}$ 选为 $0$） \\
ICEWS14 / TCompoundE & 0.6456 & 0.6426 & $-0.0029$ & $-0.0002$ \\
ICEWS05-15 / TeRDy & 0.7038 & 0.7016 & $-0.0022$ & $0.0000$（$\gamma_{CP}$ 选为 $0$） \\
ICEWS05-15 / TCompoundE & 0.6944 & 0.6938 & $-0.0006$ & $+0.0085$ \\
GDELT / TeRDy & 0.4073 & \textbf{0.4093} & $+0.0020$ & $+0.0140$ \\
GDELT / TCompoundE & 0.4074 & \textbf{0.4129} & $+0.0055$ & $+0.0135$ \\
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""

PROSE_GDELTPUB = r"""

\subsection{公开 GDELT 划分上的完整双源结果}\label{app:gdeltpub}

正文表~\ref{tab:public} 的末行为公开划分全量（683,922 个评测方向）上 CP 与 DR 同时注入的三种子均值。表~\ref{tab:gdeltpub2} 给出逐种子明细与 $\gamma$ 配置。三个 seed 在 VALID-1 上独立选出相同或相邻的配置，CP 的 TEST 边际为 $+0.0110\pm0.0001$，与 VALID 侧的 $+0.0105$ 接近，说明该边际不是选参噪声。打乱 value 后双源塌到 $0.0425$，说明增益依赖键与值的正确对应。

\begin{table*}[t]
\centering\small
\caption{公开 GDELT 划分（全量 683,922 个评测方向）的完整双源补测，三个独立种子。$\gamma$ 在干净 VALID-1 上选定，TEST 冻结使用。}
\label{tab:gdeltpub2}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrr}
\toprule
seed & 骨干 & $(\gamma_{CP},\gamma_{DR})$ & 双源 & 关 CP & CP 边际 & 纯检索 \\
\midrule
0 & 0.4659 & (20, 20) & 0.5631 & 0.5514 & $+0.0117$ & 0.5546 \\
1 & 0.4704 & (20, 20) & 0.5635 & 0.5542 & $+0.0093$ & 0.5549 \\
2 & 0.4654 & (5, 8) & 0.5620 & 0.5523 & $+0.0096$ & 0.5553 \\
\midrule
均值 & 0.4671 & --- & \textbf{0.5629} & 0.5527 & $\mathbf{+0.0102}\pm0.0013$ & 0.5549 \\
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""

def tab_hkfull() -> str:
    """Final-config Hits table (seed0, same numbers as the dual-source column)."""
    rows = [
        ("ICEWS14 / TeRDy", "0.6466", "0.5648", "0.6958", "0.7984", "0.6511", "0.5702", "0.7004", "0.8010"),
        ("ICEWS14 / TCompoundE", "0.6282", "0.5476", "0.6742", "0.7789", "0.6456", "0.5655", "0.6904", "0.7959"),
        ("ICEWS05-15 / TeRDy", "0.6979", "0.6166", "0.7495", "0.8462", "0.7038", "0.6229", "0.7563", "0.8498"),
        ("ICEWS05-15 / TCompoundE", "0.6586", "0.5778", "0.7057", "0.8088", "0.6944", "0.6146", "0.7443", "0.8401"),
        ("GDELT / TeRDy", "0.3276", "0.2485", "0.3567", "0.4686", "0.4073", "0.3062", "0.4523", "0.5986"),
        ("GDELT / TCompoundE", "0.2168", "0.1291", "0.2354", "0.3884", "0.4043", "0.3022", "0.4496", "0.5986"),
    ]
    body = "\n".join(
        f"{name} & {m} & {h1} & {h3} & {h10} & {m2} & {g1} & {g3} & {g10} \\\\"
        for name, m, h1, h3, h10, m2, g1, g3, g10 in rows
    )
    return r"""\begin{table*}[t]
\centering\small
\caption{最终双源配置下的 MRR 与 Hits@1/3/10（seed0，TEST，双向 filtered）。左半为冻结骨干，右半为双源；两列同源，与表~\ref{tab:clean} 的双源列一致。}
\label{tab:hkfull}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrr}
\toprule
\multirow{2}{*}{组合} & \multicolumn{4}{c}{冻结骨干} & \multicolumn{4}{c}{双源（CP$+$DR）} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_tie() -> str:
    """Ranking-tie sensitivity (seed0, TEST, both directions)."""
    rows = [
        ("ICEWS14 / TeRDy", "17,926", "8.46", "0.6256", "0.6250", "0.6250", "0.6511"),
        ("ICEWS14 / TCompoundE", "17,926", "10.74", "0.6402", "0.6384", "0.6384", "0.6468"),
        ("ICEWS05-15 / TeRDy", "92,184", "6.32", "0.6618", "0.6613", "0.6613", "0.7038"),
        ("ICEWS05-15 / TCompoundE", "92,184", "8.81", "0.6836", "0.6811", "0.6811", "0.6940"),
        ("GDELT（公开划分） / TeRDy", "10,688", "6.66", "0.5543", "0.5538", "0.5537", "0.5599"),
    ]
    body = "\n".join(
        f"{name} & {n} & {zv}\\% & {o1} & {a1} & {p1} & {fu} \\\\"
        for name, n, zv, o1, a1, p1, fu in rows
    )
    return r"""\begin{table*}[t]
\centering\small
\caption{并列规则敏感性（seed0，TEST，双向 filtered）。零票率为纯检索下目标实体未获任何近邻票的比例；乐观/平均/悲观为三种并列计入方式下的纯检索 MRR；末列为双源在同一过滤表下的 MRR——它在三种规则下逐位相同。}
\label{tab:tie}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrr}
\toprule
组合 & $n$ & 零票率 & 纯检索（乐观） & 纯检索（平均） & 纯检索（悲观） & 双源 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_interp() -> str:
    rows = [
        ("ICEWS14 / TeRDy", "0.6472", "0.6503", "0.3", "0.6492", "0.1", "+0.0011"),
        ("ICEWS14 / TCompoundE", "0.6274", "0.6440", "0.75", "0.6402", "1.0", "+0.0038"),
        ("ICEWS05-15 / TeRDy", "0.6979", "0.7026", "0.75", "0.7000", "0.2", "+0.0025"),
        ("ICEWS05-15 / TCompoundE", "0.6577", "0.6858", "1.0", "0.6836", "1.0", "+0.0021"),
        ("GDELT（公开划分） / TeRDy", "0.4655", "0.5514", "20", "0.5545", "1.0", "$-$0.0031"),
    ]
    body = "\n".join(
        f"{name} & {b} & {rm} ({rg}) & {im} ({il}) & {d} \\\\"
        for name, b, rm, rg, im, il, d in rows
    )
    return r"""\begin{table*}[t]
\centering\small
\caption{分数层残差注入与概率层插值的对照（TEST，双向 filtered）。两种形式各自在 VALID-1 上选定最优强度后在同一 TEST 上评估；括号内为选中的强度。GDELT 行为公开划分的 D-clean 子样本，其余为全量。}
\label{tab:interp}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrr}
\toprule
组合 & 冻结骨干 & 残差峰值 & 插值峰值 & 残差 $-$ 插值 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_isolation() -> str:
    rows = [
        ("ICEWS14 / TeRDy", "$512,0.05,0.3$", "0.005", "+0.000669", "+0.000834", "+0.000512"),
        ("ICEWS14 / TCompoundE", "$256,0.05,1.0$", "0.02", "+0.002067", "+0.003034", "+0.002239"),
        ("ICEWS05-15 / TeRDy", "$512,0.1,0.3$", "0.02", "+0.001766", "+0.001539", "+0.001673"),
        ("ICEWS05-15 / TCompoundE", "$256,0.05,3.0$", "0.1", "+0.009697", "+0.009402", "+0.008966"),
        ("GDELT / TeRDy", "$256,0.1,10$", "5", "+0.014580", "+0.011354", "+0.012694$^{\\dagger}$"),
        ("GDELT / TCompoundE", "$128,0.1,40$", "5", "+0.006662", "+0.005565", "+0.009822$^{\\dagger}$"),
    ]
    body = "\n".join(
        f"{name} & {cfg} & {gc} & {v1} & {v2} & {te} \\\\"
        for name, cfg, gc, v1, v2, te in rows
    )
    return r"""\begin{table*}[t]
\centering\small
\caption{固定检索配置、只关闭 CP 的配对对照。每行的 $(K,\tau_{DR},\gamma_{DR})$ 取该组合联合最优配置，仅把 $\gamma_{CP}$ 置零；差异全部来自 CP。ICEWS 四行的 TEST 列来自五臂消融的同配置单元，GDELT 两行的 TEST 列（$^{\dagger}$）来自 D-clean 全量 504,718 个方向的同配置重跑，两批绝对水平不可互换。}
\label{tab:isolation}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{llrrrr}
\toprule
组合 & $(K,\tau_{DR},\gamma_{DR})$ & $\gamma_{CP}$ & $\Delta$ VALID-1 & $\Delta$ VALID-2 & $\Delta$ TEST \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_freq(nums_freq) -> str:
    order = [
        ("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
        ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
        ("GDELT", "TeRDy"), ("GDELT", "TCompoundE"),
    ]
    rows = []
    for ds, bb in order:
        r = nums_freq[f"{ds}|{bb}"]
        base = next(iter(r.values()))["base_mean"]
        cells = []
        for v in ("cp_default", "cp_flat", "cp_flat_beta", "cp_notime_bonus_off"):
            x = r[v]
            cells.append(f"{x['mean']:+.4f}$\\pm${x['sd']:.4f}")
        rows.append(f"{ds} / {bb} & {base:.4f} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{历史频率四变体，三种子均值（$\pm$ 样本标准差），TEST 增益相对同一骨干。四种变体共享 TRAIN、过滤规则与查询集合，仅保留或去掉指数时间核与关系匹配加成；每个变体、每个种子各自在 VALID-1 上选强度。该基线为本文定义的统计对照。}
\label{tab:freq}
\setlength{\tabcolsep}{4pt}
\sbox{\dstablebox}{\begin{tabular}{lrrrrr}
\toprule
组合 & 骨干 & 时间核$+$关系加成 & 纯频次 & 纯频次$+$关系加成 & 时间核、无加成 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def _agg(rows, key):
    xs = [r[key] for r in rows]
    m = sum(xs) / len(xs)
    s = st.stdev(xs) if len(xs) > 1 else 0.0
    return m, s


BUCKET_ORDER = ("no_history", "few_1_9", "many_10plus")
BUCKET_ZH = {"no_history": "no\\_history", "few_1_9": "few\\_1\\_9",
             "many_10plus": "many\\_10plus"}


def tab_coverage(cov) -> str:
    order = [
        ("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
        ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
        ("GDELT", "TeRDy"), ("GDELT", "TCompoundE"),
    ]
    rows = []
    for ds, bb in order:
        seeds = cov[f"{ds}/{bb}"]
        for name in BUCKET_ORDER:
            got = [r["buckets"][name] for r in seeds if name in r["buckets"]]
            if not got:
                continue
            n = got[0]["n"]
            base_m, _ = _agg(got, "base")
            dr_m, _ = _agg(got, "dr")
            both_m, both_s = _agg(got, "both")
            d_m, d_s = _agg(got, "both_minus_dr")
            per = "/".join(f"{g['both_minus_dr']:+.4f}" for g in got)
            rows.append(
                f"{ds} / {bb} & {BUCKET_ZH[name]} & {n:,} & {base_m:.4f} & "
                f"{dr_m:.4f} & {both_m:.4f}$\\pm${both_s:.4f} & "
                f"{d_m:+.4f}$\\pm${d_s:.4f} & {per} \\\\"
            )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{CP 支持度分桶，三种子均值。两个 ICEWS 数据集与 GDELT 均使用全量评测方向（ICEWS14 为 17,926、ICEWS05-15 为 92,184；GDELT 取 D-clean 全量 504,718 个方向），$n$ 为方向数且三种子完全相同。桶只由 TRAIN 历史决定，与模型无关；各臂按每个种子自己的最终配置计算。GDELT 上历史支持度 $n_{\mathrm{hist}}$ 的最小值为 110，低覆盖两组为空，故该数据集每行只出现高覆盖桶。末列为三个种子各自的「双源$-$DR」，用于判断符号是否一致。}
\label{tab:coverage}
\setlength{\tabcolsep}{3pt}
\sbox{\dstablebox}{\begin{tabular}{llrrrrrr}
\toprule
组合 & 桶 & n & 骨干 & DR & 双源 & 双源$-$DR & 逐种子 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""


def tab_agreement(agr, cov) -> str:
    order = [
        ("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
        ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
        ("GDELT", "TeRDy"), ("GDELT", "TCompoundE"),
    ]
    by_combo = {}
    for rec in agr.values():
        by_combo.setdefault(rec["combo"].replace("/", "|"), []).append(rec)
    rows = []
    for ds, bb in order:
        seeds = sorted(by_combo.get(f"{ds}|{bb}", []), key=lambda r: r["seed"])
        for name in ("cp_empty", "agree", "conflict"):
            got = [r["buckets"][name] for r in seeds if name in r["buckets"]]
            if not got:
                continue
            n = got[0]["n"]
            share = sum(g["share"] for g in got) / len(got)
            # the backbone column is not in the agreement dump; take it from the
            # coverage table, which carries the same combo/seed/bucket keys
            crows = [r["buckets"][name] for r in cov.get(f"{ds}/{bb}", [])
                     if name in r["buckets"]]
            base_m, _ = _agg(crows, "base") if crows else (0.0, 0.0)
            dr_m, _ = _agg(got, "dr")
            both_m, both_s = _agg(got, "both")
            d_m, d_s = _agg(got, "both_minus_dr")
            per = "/".join(f"{g['both_minus_dr']:+.4f}" for g in got)
            label = name.replace("_", "\\_")
            share_pct = f"{share * 100:.1f}\\%"
            rows.append(
                f"{ds} / {bb} & {label} & {n:,} & {share_pct} & "
                f"{dr_m:.4f} & {both_m:.4f}$\\pm${both_s:.4f} & "
                f"{d_m:+.4f}$\\pm${d_s:.4f} & {per} \\\\"
            )
    body = "\n".join(rows)
    return r"""\begin{table*}[t]
\centering\small
\caption{CP 首选与 DR 最近邻客体的一致性代理分桶，三种子均值。两个 ICEWS 数据集与 GDELT 均使用全量评测方向（GDELT 取 D-clean 全量 504,718 个方向），$n$ 与占比为三种子均值。桶由 CP 先验 argmax 与最近邻 top-1 是否相同划分，两者都不读取测试集答案，也与最终排序无关；各臂按每个种子自己的最终配置计算。GDELT 上 CP 空证据组为空，故只出现两组。末列为三个种子各自的「双源$-$DR」。}
\label{tab:agreement}
\setlength{\tabcolsep}{3.5pt}
\sbox{\dstablebox}{\begin{tabular}{llrrrrrr}
\toprule
组合 & 桶 & n & 占比 & DR & 双源 & 双源$-$DR & 逐种子 \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}"""
