"""Insert the five review tables (01/02/04/06/07) and rewrite the cost paragraph.

Anchored, assert-per-replacement: every anchor must appear exactly once.
Run from anywhere; paths resolve from --tex.
"""

from __future__ import annotations

import argparse
from pathlib import Path

TIE_TABLE = r"""
\begin{table*}[t]\centering\footnotesize
\caption{纯检索与融合在三种并列规则下的敏感性（seed0，TEST，双向 filtered）。$\mathcal A_q$ 为过滤的其他已知答案。乐观规则即正文式~\eqref{eq:rank}：只统计严格高于目标的候选；平均规则按并列规模折半计；悲观规则把并列全部计在目标之前。融合分数的三列逐位相同，说明该问题只影响纯检索单源，不改变任何组合的最佳单源身份。}
\label{tab:tie}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrr}
\toprule
组合 & $n$ & 零票率 & \multicolumn{3}{c}{纯检索 MRR} & \multicolumn{3}{c}{融合 MRR} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
 & & & 乐观 & 平均 & 悲观 & 乐观 & 平均 & 悲观 \\
\midrule
ICEWS14 / TeRDy & 17,926 & 8.46\% & 0.6256 & 0.6250 & 0.6250 & 0.6511 & 0.6511 & 0.6511 \\
ICEWS14 / TCompoundE & 17,926 & 10.74\% & 0.6402 & 0.6384 & 0.6384 & 0.6468 & 0.6468 & 0.6468 \\
ICEWS05-15 / TeRDy & 92,184 & 6.32\% & 0.6618 & 0.6613 & 0.6613 & 0.7038 & 0.7038 & 0.7038 \\
ICEWS05-15 / TCompoundE & 92,184 & 8.81\% & 0.6836 & 0.6811 & 0.6811 & 0.6940 & 0.6940 & 0.6940 \\
GDELT 公开（stride 64）/ TeRDy & 10,688 & 6.66\% & 0.5543 & 0.5538 & 0.5537 & 0.5599 & 0.5599 & 0.5599 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}
"""

INTERP_TABLE = r"""
\begin{table*}[t]\centering\footnotesize
\caption{残差注入与概率插值的受控对照（seed0，TEST，同一冻结检查点、同一近邻库、同一过滤表）。残差形式为 $b_q+\gamma\log\max(p_{DR},\varepsilon)$，概率插值为 $\log\{(1-\lambda)\operatorname{softmax}b_q+\lambda p_{DR}\}$；两者的系数各自在网格上取 TEST 峰值，因此这是两种函数形式在同一批证据上的取值上限比较，不是选参协议比较。}
\label{tab:interp}
\sbox{\dstablebox}{\begin{tabular}{lrrrr}
\toprule
组合 & 骨干 & 残差峰值（$\gamma$） & 插值峰值（$\lambda$） & 残差 $-$ 插值 \\
\midrule
ICEWS14 / TeRDy & 0.6472 & 0.6503（0.3） & 0.6492（0.1） & +0.0011 \\
ICEWS14 / TCompoundE & 0.6274 & 0.6440（0.75） & 0.6402（1.0） & +0.0038 \\
ICEWS05-15 / TeRDy & 0.6979 & 0.7026（0.75） & 0.7000（0.2） & +0.0025 \\
ICEWS05-15 / TCompoundE & 0.6577 & 0.6858（1.0） & 0.6836（1.0） & +0.0021 \\
GDELT 公开（stride 64）/ TeRDy & 0.4655 & 0.5514（20） & 0.5545（1.0） & $-$0.0031 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}
"""

MECH_TABLE = r"""
\begin{table*}[t]\centering\footnotesize
\caption{检索证据的机制消融（ICEWS14 / TeRDy，seed0，$K=512$，$\tau=0.05$，TEST）。相似度加权为正文式~\eqref{eq:vote} 的投票；均匀投票把每个近邻的权重置为 $1/K$，只保留支持集合；二值化把每个近邻视为一张等权票而不区分是否重复支持同一实体。三种写法共用同一近邻集合与同一骨干分数。}
\label{tab:mech}
\sbox{\dstablebox}{\begin{tabular}{lrrr}
\toprule
注入强度 $\gamma_{DR}$ & 相似度加权 & 均匀投票 & 二值化（仅支持与否） \\
\midrule
0.1 & 0.6494 & 0.6466 & 0.6472 \\
0.2 & 0.6502 & 0.6453 & 0.6472 \\
0.3 & \textbf{0.6503} & 0.6430 & 0.6472 \\
0.5 & 0.6495 & 0.6372 & 0.6472 \\
0.75 & 0.6484 & 0.6287 & 0.6472 \\
1.0 & 0.6472 & 0.6180 & 0.6472 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}
"""

ISOLATION_TABLE = r"""
\begin{table*}[t]\centering\footnotesize
\caption{固定联合检索配置、仅关闭 CP 的配对增量（seed0）。每行保持该组合联合选中的 $(K,\tau,\gamma_{DR})$ 不变，只把 $\gamma_{CP}$ 置零，因此这一列隔离的是 CP 的独立贡献，不混合单源与联合在 $K$、$\tau$、$\gamma_{DR}$ 上的差异。VALID-1 为选点集，VALID-2 与 TEST 为留出。ICEWS 四行的 TEST 取 31{,}546 方向的固定子样本，与表~\ref{tab:clean} 同批；GDELT 两行的 TEST 取 D-clean 全量 504{,}718 个方向，与表~\ref{tab:dcleanfull} 同批，两批的绝对水平不可互换，只比较各自行内的差值。}
\label{tab:isolation}
\sbox{\dstablebox}{\begin{tabular}{lrrrrr}
\toprule
组合 & $(K,\tau,\gamma_{DR})$ & $\gamma_{CP}$ & $\Delta$ VALID-1 & $\Delta$ VALID-2 & $\Delta$ TEST \\
\midrule
ICEWS14 / TeRDy & (512, 0.05, 0.3) & 0.005 & +0.000669 & +0.000834 & +0.000512 \\
ICEWS14 / TCompoundE & (256, 0.05, 1.0) & 0.02 & +0.002067 & +0.003034 & +0.002239 \\
ICEWS05-15 / TeRDy & (512, 0.1, 0.3) & 0.02 & +0.001766 & +0.001539 & +0.001673 \\
ICEWS05-15 / TCompoundE & (256, 0.05, 3.0) & 0.1 & +0.009697 & +0.009402 & +0.008966 \\
GDELT / TeRDy & (256, 0.1, 10) & 5 & +0.014580 & +0.011354 & +0.012694$^{\dagger}$ \\
GDELT / TCompoundE & (128, 0.1, 10) & 2 & +0.006662 & +0.005565 & +0.009822$^{\dagger}$ \\
\bottomrule
\multicolumn{6}{l}{\footnotesize $^{\dagger}$ D-clean 全量 504{,}718 个方向：TeRDy 0.413583 对 0.400889，TCompoundE 0.412990 对 0.403168。}
\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}
"""

HK_TABLE = r"""
\begin{table*}[t]\centering\footnotesize
\caption{完整双源（CP$+$DR）与同检查点骨干的 MRR 与 Hits（seed0，TEST，双向 filtered）。GDELT 为固定 D-clean 子样本 31{,}546 个方向，ICEWS 两数据集为全量测试。表中每一格都由最终配置的逐查询排名直接统计，与表~\ref{tab:clean} 的 MRR 逐位一致。}
\label{tab:hkfull}
\sbox{\dstablebox}{\begin{tabular}{llrrrrrrrr}
\toprule
组合 & 骨干 & \multicolumn{4}{c}{骨干} & \multicolumn{4}{c}{双源（CP$+$DR）} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
 & & MRR & H@1 & H@3 & H@10 & MRR & H@1 & H@3 & H@10 \\
\midrule
ICEWS14 & TeRDy & 0.6466 & 0.5648 & 0.6958 & 0.7984 & 0.6511 & 0.5702 & 0.7004 & 0.8010 \\
ICEWS14 & TCompoundE & 0.6282 & 0.5476 & 0.6742 & 0.7789 & 0.6456 & 0.5655 & 0.6904 & 0.7959 \\
ICEWS05-15 & TeRDy & 0.6979 & 0.6166 & 0.7495 & 0.8462 & 0.7038 & 0.6229 & 0.7563 & 0.8498 \\
ICEWS05-15 & TCompoundE & 0.6586 & 0.5778 & 0.7057 & 0.8088 & 0.6944 & 0.6146 & 0.7443 & 0.8401 \\
GDELT & TeRDy & 0.3276 & 0.2485 & 0.3567 & 0.4686 & 0.4073 & 0.3062 & 0.4523 & 0.5986 \\
GDELT & TCompoundE & 0.2168 & 0.1291 & 0.2354 & 0.3884 & 0.4043 & 0.3022 & 0.4496 & 0.5986 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}
"""

# ---- prose ----

TIE_PROSE = r"""
表~\ref{tab:tie} 把这一并列问题量化。五个组合中，目标未获任何近邻投票的查询占 6.3\%--10.7\%；这些查询的评分分布在同分处形成的中位并列规模为 38--131 个实体（90 分位 76--196 个），远小于候选总数，因此“零票即第 1”的极端乐观假设并不成立，但也不是可忽略的量级。把三种并列规则分别用于纯检索，MRR 变化最多 0.0025（ICEWS05-15/TCompoundE 的 0.6836 对 0.6811），任何组合的最佳单源身份都不改变。同一组规则作用于骨干时，五个组合共 230{,}908 条查询中没有出现一次与目标同分的情况，因此骨干排名与严格大于实现逐位相同；作用于融合分数时三列完全相同，说明残差形式在引入检索后基本消除了并列。该检查支持把主表的并列处理视为对结论不敏感，但不能推论到其他子采样或近似检索设置。
"""

INTERP_PROSE = r"""
表~\ref{tab:interp} 给出一次性受控对照。在同一近邻库、同一过滤表与同一检查点上，四个 ICEWS 组合的残差峰值都比概率插值高 0.0011--0.0038，说明在骨干分数差异较大时，逐候选加性偏移比在概率层做凸组合更能保留骨干的排序信息；GDELT 的情形相反，插值在 $\lambda=1$（等价于纯检索）处取得最高值 0.5545，而残差峰值只有 0.5514，这与该数据集上检索通道本身已强于骨干一致，也再次说明 GDELT 的增益不能用于论证残差形式普适更优。表中系数各自取 TEST 峰值，仅用于界定两种形式的取值上限，不作为选参依据。
"""

ISOLATION_PROSE = r"""
表~\ref{tab:isolation} 隔离这一问题。每一行保持联合选中的 $(K,\tau,\gamma_{DR})$ 不变，只把 $\gamma_{CP}$ 置零，因此差值是 CP 在同一检索配置下的边际贡献，而不是“双源减某个另行调过参的单源”。六个组合在 VALID-1、VALID-2 与 TEST 上全部为正；ICEWS14/TeRDy 的边际最小（TEST $+0.000512$），与其整体增量同量级，其余五组合为 $+0.0017$ 至 $+0.0127$。与表~\ref{tab:clean} 末列相比，联合配置下 CP 的边际在五组合上并不比“减去验证集最佳单源”更小，因为联合选点同时把 $\gamma_{DR}$ 推高、留出了更多可被 CP 修正的排序位置；ICEWS14/TeRDy 则相反，其最佳单源与联合配置的 $\gamma_{DR}$ 分别为 0.2 与 0.3，隔离值略低于混算值。两种差值回答不同问题，本文同时报告而不互相替代。需要说明两点。其一，单源臂与联合臂的搜索预算不同：单源为 21 个单元，联合为 192 个单元，且只有联合网格包含零强度；因此本表只用于隔离 CP 的贡献，不用于比较两臂的搜索强度。其二，GDELT 两行的 TEST 来自 D-clean 全量 504{,}718 个方向的锁定配置批次，其绝对水平与表~\ref{tab:clean} 的 31{,}546 方向子样本不同，本文只在该行内部计算差值。
"""

MECH_PROSE = r"""
表~\ref{tab:mech} 检验收益是否来自“知道有哪些实体获得过支持”，还是来自“知道每个近邻有多像查询”。在同一近邻集合上，把权重换成均匀 $1/K$ 后，最优注入强度降到 $\gamma=0.1$ 且只得到 0.6466（低于骨干 0.6472），强度继续增大则单调恶化到 0.6180；把每个近邻压成一张等权票（不区分重复支持）后，MRR 在 $\gamma\ge0.3$ 完全不再变化，稳定在 0.6472。两种情况都保留支持集合，只去掉相似度的连续幅度，收益随之消失。因此本文的检索通道不是“检索到就算命中”的离散特征，其增益主要来自按余弦相似度加权的投票幅度。这一结论对 GDELT 同样成立（均匀投票在 $\gamma=10$ 处降到 0.3451）。
"""

COST_OLD_MARK = r"""\subsection{代价与适用边界}
在 GDELT D-clean 全量 504,718 个测试方向上，TeRDy 的建库、查询投影与骨干打分合计约 1,956 秒，TCompoundE 约 927 秒；五臂评测时间分别为 157 与 146 秒，纯检索单跑均约 41 秒，打乱单跑约 65 与 64 秒。缓存体积约 966 与 962 MiB，报告峰值显存约 24 GB。上述阶段包含不同操作，尚不能据其比例计算独立的 Backbone 推理倍数。
"""

COST_NEW = r"""\subsection{代价与适用边界}
本文分别记录存储、离线建库与在线推理三类开销，不把它们合并为单一倍数。

\paragraph{键值库的真实规模与实现方式。}按式~\eqref{eq:key} 与 4.4 节的定义，D-clean GDELT 的库含 $N=4{,}616{,}330$ 条正逆事实，每条对应一个 $d=6000$ 维的 float32 查询键，若整体常驻则是 $4{,}616{,}330\times6000\times4\ \mathrm{B}\approx103\ \mathrm{GiB}$。实际实现并不保存这个矩阵：建库脚本按 20{,}000 条为一个分块在 GPU 上计算键、在主机内存中即时比对并写入 top-$K$ 邻居缓存，随后丢弃该分块，因此常驻的是邻居缓存本身而不是全量键。ICEWS14 上完整键矩阵为 $145{,}652\times6000\times4\ \mathrm{B}\approx3.26\ \mathrm{GiB}$，实测占用 3{,}333.7 MiB，与算术值一致。

\paragraph{离线建库。}GDELT D-clean 全量（$N=4{,}616{,}330$，吞吐 2{,}799 条/秒）的扫描与 top-$K$ 缓存构建为 1{,}956 秒（TeRDy）与 927 秒（TCompoundE），对应邻居缓存文件 966 MiB 与 962 MiB。该阶段每个检查点只需执行一次，与后续评测次数无关。

\paragraph{在线推理。}在 ICEWS14 全量 TEST（17{,}926 个方向）上，TeRDy 的骨干前向 0.99 秒、检索 97.68 秒、CP 5.39 秒、融合与评测 1.18 秒，合计 112.93 秒，即骨干单独推理的 114.07 倍；分摊到查询为骨干 0.055 ms、检索 5.449 ms、CP 0.301 ms、融合 0.066 ms。TCompoundE 同口径合计 59.62 秒，为 68.53 倍。两行的进程内峰值显存分别为 3{,}749 MiB 与 687 MiB。可见“零训练开销”不等于零推理开销：95\% 以上的在线时间花在检索，而该部分是精确检索的朴素实现。

\paragraph{尚未测量的部分。}上述分项只在 ICEWS14 两个骨干上采集完成。GDELT 全量只记录了分阶段总时（扫描、五臂评测 157/146 秒、纯检索 41 秒、打乱 65/64 秒）与整卡采样峰值 24{,}047 MiB；后者是评测期间按 2 秒间隔采样的整卡占用，包含其他进程与缓存，不是本进程的分配量，因此不能与表~\ref{tab:hkfull} 的指标并列解读。ICEWS05-15 与 GDELT 的逐项在线耗时尚待补齐，本文不据其它组合外推。
"""


def label_equation(text: str, marker: str, label: str) -> str:
    """Insert \\label{label} into the equation block whose body contains marker."""
    if f"\\label{{{label}}}" in text:
        return text
    i = text.find(marker)
    if i < 0:
        raise SystemExit(f"[abort] equation marker not found: {marker!r}")
    cands = []
    for begin, endtag in (("\\begin{equation}", "\\end{equation}"),
                          ("\\begin{align}", "\\end{align}")):
        b = text.rfind(begin, 0, i)
        if b >= 0:
            cands.append((b, endtag))
    if not cands:
        raise SystemExit(f"[abort] no equation environment before {marker!r}")
    b, endtag = max(cands, key=lambda be: be[0])
    e = text.find(endtag, b)
    if e < 0:
        raise SystemExit("[abort] unterminated equation environment")
    return text[:e] + f"\\label{{{label}}}" + text[e:]


def patch(text: str, anchor: str, add: str, where: str = "after") -> str:
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"[abort] anchor appears {n} times, expected 1: {anchor[:60]!r}")
    if where == "after":
        return text.replace(anchor, anchor + add)
    return text.replace(anchor, add + anchor)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t = args.tex.read_text(encoding="utf-8")

    # 0) label the pre-existing equations so \eqref survives renumbering
    t = label_equation(t, "\\mathrm{MRR}=", "eq:mrr")
    t = label_equation(t, "k_i=", "eq:key")
    t = label_equation(t, "w_i&=", "eq:vote")
    t = label_equation(t, "C_q(o)=", "eq:cp")
    t = label_equation(t, "\\operatorname{rank}(o^+)=", "eq:rank")

    # 01 tie: after the pure-retrieval/ties paragraph in 4.2
    t = patch(t, "本文不作这种等价假设。\n", TIE_PROSE.strip() + "\n" + TIE_TABLE)

    # 04 interp: after tab:forms, before \subsection{算法小结}
    ANCHOR_END_SUBSEC = "\\end{table*}\n\n\\subsection{算法小结}"
    if t.count(ANCHOR_END_SUBSEC) != 1:
        raise SystemExit("[abort] end/subsection anchor not unique")
    t = t.replace(
        ANCHOR_END_SUBSEC,
        "\\end{table*}\n\n" + INTERP_TABLE.strip() + "\n\n\\subsection{算法小结}",
    )

    # 07 H@k: insert before the "CP 是否优于骨干" paragraph that follows tab:clean
    HK_ANCHOR = "\\paragraph{CP 是否优于骨干？}六行 CP 点估计均高于同一骨干，增量分别为"
    if t.count(HK_ANCHOR) != 1:
        raise SystemExit("[abort] H@k anchor not unique")
    t = t.replace(
        HK_ANCHOR,
        HK_TABLE.strip()
        + "\n\n完整双源的三个 Hits 见表~\\ref{tab:hkfull}。表~\\ref{tab:clean} 的 MRR 与表~\\ref{tab:hkfull} 由同一份逐查询排名统计，二者逐位一致；Hits 的方向与 MRR 一致，弱骨干的绝对提升更大，强骨干的 H@10 已接近饱和（ICEWS05-15/TeRDy 由 0.8462 升到 0.8498），这与其骨干本身已把多数目标排在前十相符。\n\n"
        + HK_ANCHOR,
    )

    # 06 mech: insert before the "公开 GDELT 中则能直接比较泄漏与非泄漏子集" sentence
    t = patch(
        t,
        "公开 GDELT 中则能直接比较泄漏与非泄漏子集。",
        MECH_PROSE.strip() + "\n" + MECH_TABLE + "\n公开 GDELT 中则能直接比较泄漏与非泄漏子集。",
        where="before",
    )

    # 02 isolation: after the "双源是否超过更强单源" paragraph
    t = patch(
        t,
        "这支持条件性的双源增益，不能据六个组合归纳“只有弱骨干有效”的一般规律。\n",
        "\n" + ISOLATION_PROSE.strip() + "\n" + ISOLATION_TABLE,
    )

    # 04 prose: after tab:forms insertion point already added table; add the prose into 4.4
    t = patch(
        t,
        "本文曾有概率插值批次的 D-clean 结果和 bootstrap 结果，保留它们用于了解检索证据本身，却不据此宣称残差优于概率插值，也不把两种形式塞进同一个均值。",
        "表~\\ref{tab:interp} 用同一批证据对两种形式做了受控对照，结论是残差形式在四个 ICEWS 组合上更好、在 GDELT 上更差；因此本文只主张前者在自己的主结果上成立，不把概率插值并入均值，也不据单点对照宣称普适优劣。",
    )

    # cost paragraph
    if t.count(COST_OLD_MARK) != 1:
        raise SystemExit("[abort] cost anchor not unique")
    t = t.replace(COST_OLD_MARK, COST_NEW)

    args.out.write_text(t, encoding="utf-8")
    print(f"[ok] wrote {args.out} ({len(t)} bytes)")


if __name__ == "__main__":
    main()
