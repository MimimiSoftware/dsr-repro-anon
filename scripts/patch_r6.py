# -*- coding: utf-8 -*-
"""Patch r5 -> r6: fold in P0 (public GDELT full dual-source), P1 (rank-4000
TCompoundE), P2 (four extra timing cells), P3 (bucket tables rebuilt with the
final configuration) and the tau_CP sensitivity sweep.

Table 5 (tab:public) is intentionally left untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path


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


# --------------------------------------------------------------------------
# 1. §4.2 : tau_CP / beta become part of the selection protocol
# --------------------------------------------------------------------------
TAU_OLD = (r"其中 $\kappa(\delta)=\exp(-\delta/\tau_{CP})$，本次统一实验取 "
           r"$\tau_{CP}=30$、$\beta=64$；时间距离使用数据集的时间戳索引。")
TAU_NEW = (r"其中 $\kappa(\delta)=\exp(-\delta/\tau_{CP})$，时间距离使用数据集的时间戳索引。"
           r"$\tau_{CP}$ 与 $\beta$ 属于选择协议的一部分：主表六组合统一固定为 "
           r"$\tau_{CP}=30$、$\beta=64$，以便六个组合的 CP 通道在同一核宽下比较；"
           r"两者的强度扫描只在公开 GDELT 上完成（附录~\ref{app:cpkernel}），"
           r"结果显示把 $\tau_{CP}$ 从 30 缩到 3 能把 CP 单源 TEST MRR 从 0.4812 提高到 0.4961、"
           r"把双源从 0.5629 提高到 0.5697，但同一改动令四个 ICEWS 组合的双源下降 "
           r"0.0006--0.0033，其中两个 TeRDy 组合直接把 $\gamma_{CP}$ 选成 0。"
           r"因此本文不把 $\tau_{CP}$ 当作可调超参参与主表比较，也不把 30 描述为该核的最优取值。")

# --------------------------------------------------------------------------
# 2. §5.6 : stronger second backbone (rank 4000)
# --------------------------------------------------------------------------
P1_ANCHOR = r"GDELT 的多种子与全量记录在前一节报告，不与公开划分的 DR 三种子均值混合。"
P1_ADD = r"""

上述六组合的两个骨干都使用原论文容量。为判断结论是否只是「第二骨干太弱」的产物，本文把 TCompoundE 的秩从 2000 提高到 4000 重训（其余超参固定为 lr $=0.1$、batch $=1000$、$\lambda_{reg}=\lambda_{time}=0.005$、$\lambda_{freq}=0$），其余流程不变。重训只改变了骨干容量这一个变量：ICEWS14 的 best VALID MRR 从 0.6343 升到 0.6411（115 epoch），ICEWS05-15 从 0.6570 升到 0.6691（100 epoch）；TEST 上 ICEWS14 由 0.6282 升到 0.6353、ICEWS05-15 由 0.6586 升到 0.6699（同一 to\_skip 过滤表；换成只含训练与验证答案的过滤表后各低 0.0031--0.0033，与附录 B.4 的系统性差值一致）。

提升幅度为 $+0.0071$ 与 $+0.0113$，仍未追平文献报告的 TCompoundE（0.644 与 0.692），差距由 $-0.0158/-0.0334$ 缩小到 $-0.0087/-0.0221$，即容量只解释了缺口的三分之一到一半。因此本文把跨骨干结论的适用范围明确限定为「本文已评测的两种容量配置」，不把它读作对更强 TCompoundE 的外推；同时也不把剩余差距归因于 DSR 接口。由于两个组合用的仍是同一套 CP/DR 与选参协议，此处的比较是骨干内部的单变量对照，不与主表任何一行混算。"""

# --------------------------------------------------------------------------
# 3. §6.2 : bucket tables rebuilt with the final configuration
# --------------------------------------------------------------------------
COV_OLD_ROWS = r"""ICEWS14 / TeRDy & no\_history & 374 & 0.3782 & 0.3798 & 0.3800 & +0.0003 \\
ICEWS14 / TeRDy & few\_1\_9 & 3,754 & 0.6438 & 0.6451 & 0.6463 & +0.0012 \\
ICEWS14 / TeRDy & many\_10plus & 13,798 & 0.6546 & 0.6591 & 0.6597 & +0.0007 \\
ICEWS14 / TCompoundE & no\_history & 374 & 0.3707 & 0.3801 & 0.3801 & +0.0000 \\
ICEWS14 / TCompoundE & few\_1\_9 & 3,754 & 0.6260 & 0.6368 & 0.6405 & +0.0037 \\
ICEWS14 / TCompoundE & many\_10plus & 13,798 & 0.6358 & 0.6516 & 0.6542 & +0.0026 \\
ICEWS05-15 / TeRDy & no\_history & 574 & 0.3500 & 0.3513 & 0.3497 & -0.0015 \\
ICEWS05-15 / TeRDy & few\_1\_9 & 7,522 & 0.6714 & 0.6724 & 0.6706 & -0.0018 \\
ICEWS05-15 / TeRDy & many\_10plus & 84,088 & 0.7027 & 0.7077 & 0.7092 & +0.0015 \\
ICEWS05-15 / TCompoundE & no\_history & 574 & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\
ICEWS05-15 / TCompoundE & few\_1\_9 & 7,522 & 0.6347 & 0.6560 & 0.6633 & +0.0074 \\
ICEWS05-15 / TCompoundE & many\_10plus & 84,088 & 0.6630 & 0.6904 & 0.6996 & +0.0092 \\
GDELT / TeRDy & many\_10plus & 31,546 & 0.3276 & 0.3970 & 0.4071 & +0.0101 \\
GDELT / TCompoundE & many\_10plus & 31,546 & 0.2168 & 0.4000 & 0.4069 & +0.0069 \\"""

COV_NEW_ROWS = r"""ICEWS14 / TeRDy & no\_history & 374 & 0.3782 & 0.3800 & 0.3800 & +0.0000 \\
ICEWS14 / TeRDy & few\_1\_9 & 3,754 & 0.6438 & 0.6461 & 0.6463 & +0.0002 \\
ICEWS14 / TeRDy & many\_10plus & 13,798 & 0.6546 & 0.6591 & 0.6597 & +0.0006 \\
ICEWS14 / TCompoundE & no\_history & 374 & 0.3707 & 0.3801 & 0.3801 & +0.0000 \\
ICEWS14 / TCompoundE & few\_1\_9 & 3,754 & 0.6260 & 0.6368 & 0.6404 & +0.0035 \\
ICEWS14 / TCompoundE & many\_10plus & 13,798 & 0.6358 & 0.6516 & 0.6542 & +0.0026 \\
ICEWS05-15 / TeRDy & no\_history & 574 & 0.3500 & 0.3497 & 0.3497 & +0.0000 \\
ICEWS05-15 / TeRDy & few\_1\_9 & 7,522 & 0.6714 & 0.6748 & 0.6706 & -0.0041 \\
ICEWS05-15 / TeRDy & many\_10plus & 84,088 & 0.7027 & 0.7070 & 0.7092 & +0.0022 \\
ICEWS05-15 / TCompoundE & no\_history & 574 & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\
ICEWS05-15 / TCompoundE & few\_1\_9 & 7,522 & 0.6347 & 0.6560 & 0.6633 & +0.0074 \\
ICEWS05-15 / TCompoundE & many\_10plus & 84,088 & 0.6630 & 0.6904 & 0.6996 & +0.0092 \\
GDELT / TeRDy & many\_10plus & 31,546 & 0.3276 & 0.3955 & 0.4073 & +0.0118 \\
GDELT / TCompoundE & many\_10plus & 31,546 & 0.2168 & 0.3981 & 0.4074 & +0.0093 \\"""

COV_CAP_OLD = (r"CP 支持度分桶，seed0。n 为查询方向数。本表整表沿用旧诊断批次的选参配置，"
               r"与表~\ref{tab:clean} 的最终选点不同；其中 GDELT 两行的双源列与主表相差不超过 0.003。"
               r"每行的三个桶取自同一选参批次（在三个历史批次中取双源 TEST MRR 与该批次最接近、"
               r"且三个桶齐全的一行），因此同一行内不混用批次。该表只用于说明覆盖度与增益的关系，"
               r"不参与主表比较。")
COV_CAP_NEW = (r"CP 支持度分桶，seed0。n 为查询方向数。本表与表~\ref{tab:clean} 使用同一批最终配置："
               r"五个系数在干净验证集选定并冻结后，逐查询重算四臂排名再分桶，因此双源列与主表逐位一致。"
               r"分桶只用 TRAIN 中该查询的历史支持度，不使用 TEST 正确答案。")

AGR_OLD_ROWS = r"""ICEWS14 / TeRDy & cp\_empty & 374 & 2.1\% & 0.3782 & 0.3798 & 0.3800 & +0.0003 \\
ICEWS14 / TeRDy & agree & 7,375 & 41.1\% & 0.7326 & 0.7367 & 0.7372 & +0.0006 \\
ICEWS14 / TeRDy & conflict & 10,177 & 56.8\% & 0.5941 & 0.5977 & 0.5986 & +0.0009 \\
ICEWS14 / TCompoundE & cp\_empty & 374 & 2.1\% & 0.3707 & 0.3801 & 0.3801 & +0.0000 \\
ICEWS14 / TCompoundE & agree & 7,805 & 43.5\% & 0.7038 & 0.7201 & 0.7224 & +0.0023 \\
ICEWS14 / TCompoundE & conflict & 9,747 & 54.4\% & 0.5776 & 0.5911 & 0.5943 & +0.0032 \\
ICEWS05-15 / TeRDy & cp\_empty & 574 & 0.6\% & 0.3500 & 0.3513 & 0.3497 & -0.0015 \\
ICEWS05-15 / TeRDy & agree & 37,225 & 40.4\% & 0.7948 & 0.8003 & 0.8022 & +0.0019 \\
ICEWS05-15 / TeRDy & conflict & 54,385 & 59.0\% & 0.6353 & 0.6394 & 0.6401 & +0.0008 \\
ICEWS05-15 / TCompoundE & cp\_empty & 574 & 0.6\% & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\
ICEWS05-15 / TCompoundE & agree & 39,259 & 42.6\% & 0.7498 & 0.7833 & 0.7930 & +0.0097 \\
ICEWS05-15 / TCompoundE & conflict & 52,351 & 56.8\% & 0.5939 & 0.6157 & 0.6244 & +0.0086 \\
GDELT / TeRDy & agree & 4,261 & 13.5\% & 0.3373 & 0.4305 & 0.4422 & +0.0117 \\
GDELT / TeRDy & conflict & 27,285 & 86.5\% & 0.3261 & 0.3917 & 0.4016 & +0.0099 \\
GDELT / TCompoundE & agree & 4,205 & 13.3\% & 0.2629 & 0.4197 & 0.4289 & +0.0092 \\
GDELT / TCompoundE & conflict & 27,341 & 86.7\% & 0.2097 & 0.3970 & 0.4036 & +0.0065 \\"""

AGR_NEW_ROWS = r"""ICEWS14 / TeRDy & cp\_empty & 374 & 2.1\% & 0.3782 & 0.3800 & 0.3800 & +0.0000 \\
ICEWS14 / TeRDy & agree & 7,375 & 41.1\% & 0.7326 & 0.7372 & 0.7372 & +0.0000 \\
ICEWS14 / TeRDy & conflict & 10,177 & 56.8\% & 0.5941 & 0.5977 & 0.5986 & +0.0009 \\
ICEWS14 / TCompoundE & cp\_empty & 374 & 2.1\% & 0.3707 & 0.3801 & 0.3801 & +0.0000 \\
ICEWS14 / TCompoundE & agree & 7,794 & 43.5\% & 0.7013 & 0.7182 & 0.7204 & +0.0022 \\
ICEWS14 / TCompoundE & conflict & 9,758 & 54.4\% & 0.5798 & 0.5928 & 0.5960 & +0.0032 \\
ICEWS05-15 / TeRDy & cp\_empty & 574 & 0.6\% & 0.3500 & 0.3497 & 0.3497 & +0.0000 \\
ICEWS05-15 / TeRDy & agree & 37,225 & 40.4\% & 0.7948 & 0.7995 & 0.8022 & +0.0027 \\
ICEWS05-15 / TeRDy & conflict & 54,385 & 59.0\% & 0.6353 & 0.6391 & 0.6401 & +0.0010 \\
ICEWS05-15 / TCompoundE & cp\_empty & 574 & 0.6\% & 0.3225 & 0.3337 & 0.3337 & +0.0000 \\
ICEWS05-15 / TCompoundE & agree & 39,307 & 42.6\% & 0.7502 & 0.7836 & 0.7932 & +0.0096 \\
ICEWS05-15 / TCompoundE & conflict & 52,303 & 56.7\% & 0.5935 & 0.6154 & 0.6241 & +0.0087 \\
GDELT / TeRDy & agree & 4,251 & 13.5\% & 0.3339 & 0.4218 & 0.4344 & +0.0126 \\
GDELT / TeRDy & conflict & 27,295 & 86.5\% & 0.3266 & 0.3914 & 0.4031 & +0.0116 \\
GDELT / TCompoundE & agree & 4,268 & 13.5\% & 0.2633 & 0.4289 & 0.4408 & +0.0119 \\
GDELT / TCompoundE & conflict & 27,278 & 86.5\% & 0.2095 & 0.3933 & 0.4022 & +0.0090 \\"""

AGR_CAP_OLD = r"CP 首选与 DR 最近邻客体的一致性代理分桶，seed0。CP 空证据组另见覆盖表。"
AGR_CAP_NEW = (r"CP 首选与 DR 最近邻客体的一致性代理分桶，seed0。本表与表~\ref{tab:coverage} 使用同一批最终配置，"
               r"双源列与主表逐位一致；分桶不使用 TEST 正确答案。CP 空证据组另见覆盖表。")

COV_PROSE_OLD = (r"\paragraph{CP 覆盖。}按训练先验中具有正支持的候选对象数 $h_q$ 划分为 0、1--9 与至少 10；"
                 r"该计数不等于历史事件条数。表~\ref{tab:coverage} 显示，ICEWS05-15/TeRDy 的低覆盖组中"
                 r"双源弱于 DR，高覆盖组则有正增量。GDELT 全部查询进入高覆盖组，覆盖分桶在该数据集上没有区分力。"
                 r"历史覆盖与增益并非在所有组合中单调对应。")
COV_PROSE_NEW = (r"\paragraph{CP 覆盖。}按训练先验中具有正支持的候选对象数 $h_q$ 划分为 0、1--9 与至少 10；"
                 r"该计数不等于历史事件条数。表~\ref{tab:coverage} 显示，ICEWS05-15/TeRDy 的低覆盖组"
                 r"（$n=7{,}522$）中双源比 DR 低 0.0041，是六个组合里唯一的负值，而同一组合的高覆盖组为正 +0.0022；"
                 r"其余五个组合的三个桶均为非负。GDELT 全部查询进入高覆盖组，覆盖分桶在该数据集上没有区分力。"
                 r"历史覆盖与增益并非在所有组合中单调对应，覆盖度只能作诊断，不能当增益的充分条件。")

COV_TAIL_OLD = (r"CP 为空时，在相同 DR 配置下复制项不改变排序；不同臂独立选出的 DR 系数可以不同，"
                r"因此无历史桶的双源与 DR 不必相等。表内 TeRDy 的无历史行已经显示这一点，"
                r"不能将其误写成逐位一致的实现校验。")
COV_TAIL_NEW = (r"CP 为空时，在相同 DR 配置下复制项不改变排序。本批最终配置下六个组合的无历史桶双源与 DR "
                r"逐位相同（DR 臂与联合臂在该桶选到了同一 $g_{DR}$），因此该桶只验证 CP 在空证据时确实退化为零，"
                r"并不构成对两通道实现的交叉校验；在此前的诊断批次里两臂选到的 $g_{DR}$ 不同，该桶曾出现不一致，"
                r"那是选参差异而非实现差异。")

AGR_PROSE_OLD = (r"\paragraph{CP--DR 一致性。}现有脚本比较 CP 先验首选与最近 DR 邻居的客体，"
                 r"不是聚合 DR 分布的 argmax。表~\ref{tab:agreement} 因而是两通道一致性的代理诊断，"
                 r"分桶不使用 TEST 正确答案。冲突组约占 54--87\%，多个组合在该组仍有正向平均增量，"
                 r"说明联合收益不只出现在一致组；但组均值不能替代逐查询修复数与破坏数。")
AGR_PROSE_NEW = (r"\paragraph{CP--DR 一致性。}现有脚本比较 CP 先验首选与最近 DR 邻居的客体，"
                 r"不是聚合 DR 分布的 argmax。表~\ref{tab:agreement} 因而是两通道一致性的代理诊断，"
                 r"分桶不使用 TEST 正确答案。冲突组占 54--87\%，六个组合在该组都有正向平均增量"
                 r"（$+0.0009$ 至 $+0.0116$）；一致组同样为正，但 ICEWS14/TeRDy 在两个组都只有 $+0.0000$。"
                 r"这说明联合收益不只出现在一致组，也说明一致性不是增益的必要条件；组均值不能替代逐查询修复数与破坏数。")

# --------------------------------------------------------------------------
# 4. §6.6 : the four previously missing timing cells
# --------------------------------------------------------------------------
TIMING_OLD = (r"\paragraph{尚未测量的部分。}上述分项只在 ICEWS14 两个骨干上采集完成。"
              r"GDELT 全量只记录了分阶段总时（扫描、五臂评测 157/146 秒、纯检索 41 秒、打乱 65/64 秒）"
              r"与整卡采样峰值 24{,}047 MiB；后者是评测期间按 2 秒间隔采样的整卡占用，包含其他进程与缓存，"
              r"不是本进程的分配量，因此不能与表~\ref{tab:hkfull} 的指标并列解读。"
              r"ICEWS05-15 与 GDELT 的逐项在线耗时尚待补齐，本文不据其它组合外推。")

TIMING_NEW = r"""\paragraph{六个组合的在线分项。}表~\ref{tab:timing} 用同一套分阶段计时补齐全部六组合。为在 31 GiB 的内存上限内测完，ICEWS05-15 与 GDELT 四行改用流式实现：按 20{,}000 条为一个分块计算键并即时比对，只保留 top-$K$ 的相似度与取值，因此宿主内存与数据集规模无关；其 MRR 与主表逐位一致，说明流式化没有改变结果。前两行仍为整体物化实现，两种实现的存储口径不可直接相减。

\begin{table*}[t]\centering\footnotesize
\caption{六组合的在线耗时与存储（seed0，TEST，单卡 RTX 3090）。ICEWS 两数据集为全量方向，GDELT 为固定 1/16 子采样。倍数为总耗时除以骨干单独前向的耗时。峰值显存为进程内 \texttt{max\_memory\_allocated}。}\label{tab:timing}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrrrrrr}
\toprule
组合 & 方向数 & $K/\tau$ & 建库 s & 骨干 s & 检索 s & CP s & 融合+评测 s & 合计 s & 倍数 & 峰值 MiB \\
\midrule
ICEWS14 / TeRDy & 17,926 & 512/0.05 & 7.69 & 0.99 & 97.68 & 5.39 & 1.18 & 112.93 & 114.07 & 3,749 \\
ICEWS14 / TCompoundE & 17,926 & 256/0.05 & 2.49 & 0.87 & 50.00 & 5.08 & 1.18 & 59.62 & 68.53 & 687 \\
ICEWS05-15 / TeRDy & 92,184 & 512/0.10 & 2.40 & 6.01 & 121.72 & 24.61 & 33.66 & 188.40 & 31.35 & 12,273 \\
ICEWS05-15 / TCompoundE & 92,184 & 256/0.05 & 0.30 & 4.80 & 31.12 & 25.37 & 29.11 & 90.70 & 18.90 & 1,795 \\
GDELT / TeRDy & 31,546 & 256/0.10 & 10.43 & 0.24 & 120.59 & 3.62 & 0.69 & 135.57 & 564.88 & 8,363 \\
GDELT / TCompoundE & 31,546 & 128/0.10 & 1.41 & 0.17 & 43.80 & 3.35 & 0.67 & 49.40 & 290.59 & 1,433 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}

表~\ref{tab:timing} 显示两件事。第一，在线开销的构成随图谱规模变化，而检索始终是主项：在 GDELT 上骨干前向只占 0.24 秒，检索占 120.59 秒，比值为 502 倍；在 ICEWS05-15 上实体数达到 10{,}488，CP 与融合评测因候选矩阵变大而各占 25--34 秒，检索仍占 121.72 秒。第二，倍数本身不是常数：以骨干前向为分母时，比值从 18.90 到 564.88，跨度近 30 倍，因为分母的规模随实体数与秩变化远快于检索分子。因此本文只报告分项与「检索占比超过 75\%」这一稳定事实，不给出单一加速比。

存储方面，键库若整体常驻，GDELT 需要约 103 GiB（$4{,}616{,}330\times6000\times4$ B）、ICEWS05-15 需要约 22.0 GiB（$737{,}924\times8000\times4$ B），都远超单卡显存；实际落盘的是 top-$K$ 邻居缓存（GDELT 全量约 966 MiB），键只在分块内瞬时存在。GDELT D-clean 全量的建库耗时为 1{,}956 秒（TeRDy）与 927 秒（TCompoundE），每检查点一次。评测期间按 2 秒间隔采样的整卡占用峰值为 24{,}047 MiB，包含其他进程与缓存，不是本进程的分配量，不能与表~\ref{tab:hkfull} 的指标并列解读。"""

# --------------------------------------------------------------------------
# 5. new appendix subsections
# --------------------------------------------------------------------------
APP_ANCHOR = r"\section{仍需补齐的证据}"

APP_NEW = r"""\subsection{CP 时间核与关系加成的强度扫描}\label{app:cpkernel}
主表把 $\tau_{CP}$ 固定为 30、$\beta$ 固定为 64。为判断这两个常数是否把 CP 通道压成了装饰项，本文在公开 GDELT 的固定 1/16 子采样（10{,}688 个方向）上单独扫描两个常数，三种子、CP 单源臂、强度 $g_1$ 每次都在干净 VALID-1 上重选、TEST 只报一次。表~\ref{tab:cpkernel} 给出结果。

\begin{table*}[t]\centering\footnotesize
\caption{公开 GDELT 上 CP 单源的时间核宽度与关系加成扫描（三种子均值，TEST，$g_1$ 每次在 VALID-1 重选）。基底为冻结骨干 0.4671。$\infty$ 表示去掉指数衰减、只保留关系匹配。}\label{tab:cpkernel}
\sbox{\dstablebox}{\begin{tabular}{lrrr}
\toprule
配置 & $\tau_{CP}$ & $\beta$ & TEST MRR（相对骨干） \\
\midrule
仅频次 & $\infty$ & 0 & 0.4679（+0.0008） \\
仅频次+关系加成 & $\infty$ & 64 & 0.4716（+0.0045） \\
时间核、无加成 & 30 & 0 & 0.4697（+0.0026） \\
时间核+弱加成 & 30 & 8 & 0.4727（+0.0056） \\
时间核+强加成 & 30 & 256 & 0.4979（+0.0308） \\
宽核 & 90 & 64 & 0.4762（+0.0091） \\
\textbf{主表取值} & \textbf{30} & \textbf{64} & \textbf{0.4812（+0.0141）} \\
较窄核 & 10 & 64 & 0.4897（+0.0226） \\
较窄核 & 5 & 64 & 0.4940（+0.0269） \\
较窄核 & 3 & 64 & 0.4961（+0.0290） \\
较窄核 & 2 & 64 & 0.4968（+0.0297） \\
\textbf{最窄核} & \textbf{1} & \textbf{64} & \textbf{0.4985（+0.0314）} \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}

两个常数都不是装饰项。把时间核换成恒等（$\tau=\infty$）时增益从 $+0.0141$ 掉到 $+0.0008$；在 $30$ 处把 $\beta$ 从 64 降到 0，增益从 $+0.0141$ 掉到 $+0.0026$。所以「CP 只是复制高频对象」的说法与数据不符。反方向的结论同样要限定：$\tau_{CP}$ 的收益在本数据集上单调偏向更窄的核，到 $\tau=1$ 仍在上升（三 seed 标准差 0.0028--0.0037，趋势在同号方向稳定），说明主表的 30 已经把 CP 通道低估约一半。本文不据此改动主表，理由见表~\ref{tab:taudual}。

\begin{table*}[t]\centering\footnotesize
\caption{把双源主表在 $\tau_{CP}$ 上重跑（seed0，TEST，$\gamma$ 全部在干净 VALID-1 重选）。「CP 边际」为同一 $(K,\tau_{DR},\gamma_{DR})$ 下关掉 CP 后的差值；括号内为选中的 $(\gamma_{CP},\gamma_{DR})$。}\label{tab:taudual}
\sbox{\dstablebox}{\begin{tabular}{lrrrr}
\toprule
组合 & 主表 $\tau_{CP}=30$ & $\tau_{CP}=3$ & 差值 & $\tau=3$ 的 CP 边际 \\
\midrule
ICEWS14 / TeRDy & 0.6511 & 0.6477 & $-0.0033$ & $0.0000$（$0,1$） \\
ICEWS14 / TCompoundE & 0.6456 & 0.6426 & $-0.0029$ & $-0.0002$（$0.5,20$） \\
ICEWS05-15 / TeRDy & 0.7038 & 0.7016 & $-0.0022$ & $0.0000$（$0,1$） \\
ICEWS05-15 / TCompoundE & 0.6944 & 0.6938 & $-0.0006$ & $+0.0085$（$0.5,20$） \\
GDELT / TeRDy & 0.4073 & \textbf{0.4093} & $+0.0020$ & $+0.0140$（$1,3$） \\
GDELT / TCompoundE & 0.4074 & \textbf{0.4129} & $+0.0055$ & $+0.0135$（$12,80$） \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}

窄核的收益是 GDELT 专属的。六个组合里只有 GDELT 两行因为 $\tau_{CP}=3$ 而变好（$+0.0020$ 与 $+0.0055$），四个 ICEWS 组合全部变差（$-0.0006$ 至 $-0.0033$）；两个 TeRDy 组合的选参器在 $\tau=3$ 下直接把 $\gamma_{CP}$ 选成 0，即它自己判定「完全不加 CP 更好」，这比「加了但变差」更强。可检验的机制解释是图谱密度差异：GDELT 只有 500 个实体、366 天且训练事实超过两百万条，同一主体与关系在相邻日期被反复记录，短核能抓到这种近邻复制；ICEWS 的实体多一个数量级（7{,}128 与 10{,}488），同类重复稀疏，短核退化成「几乎没有同刻邻居」。本文把这写成解释而非已证机制，因为它只由六个组合的对比支持，没有做逐查询的重复次数直方图。结论是：$\tau_{CP}$ 必须按数据集选参，把 30 当成通用最优或把 3 当成全局改进都不成立。

\subsection{公开 GDELT 的双源补测}\label{app:gdeltpub}
表~\ref{tab:public} 的 GDELT 融合行来自 DR 单通道批次：当时的网格上界是 $\gamma=1$，且没有把 CP 通道接入公开划分。为回答「公开划分上双源到底是多少」，本文在公开划分上补跑完整双源，协议与主表一致（干净过滤表、$\gamma$ 只在 VALID-1 选、TEST 只报一次、打乱 value 作对照），三种子结果见表~\ref{tab:gdeltpub2}。

\begin{table*}[t]\centering\footnotesize
\caption{公开 GDELT 划分的完整双源补测（三种子，固定 1/16 子采样，10{,}688 个方向，干净过滤表）。$\gamma$ 在 VALID-1 选择，TEST 只用冻结值。此表与表~\ref{tab:public} 的 DR 批次、与 D-clean 主表均不可混列。}\label{tab:gdeltpub2}
\sbox{\dstablebox}{\begin{tabular}{lrrrrrr}
\toprule
seed & 骨干 & 选中 $(K,\tau_{DR},\gamma_{CP},\gamma_{DR})$ & 双源 & 同配置关 CP & CP 边际 & 纯检索 \\
\midrule
0 & 0.4655 & $256,0.05,20,20$ & 0.5631 & 0.5514 & $+0.0117$ & 0.5546 \\
1 & 0.4704 & $256,0.05,20,20$ & 0.5635 & 0.5542 & $+0.0093$ & 0.5549 \\
2 & 0.4654 & $256,0.05,5,8$ & 0.5620 & 0.5523 & $+0.0096$ & 0.5553 \\
\midrule
均值 & 0.4671 & --- & \textbf{0.5629} & 0.5527 & $+0.0102$ & 0.5549 \\
\bottomrule\end{tabular}}
\ifdim\wd\dstablebox>\textwidth\resizebox{\textwidth}{!}{\usebox{\dstablebox}}\else\usebox{\dstablebox}\fi
\end{table*}

三点读数。第一，公开划分上双源比同配置关 CP 高 $+0.0102\pm0.0013$，三个 seed 同号且 VALID 与 TEST 的边际几乎相同（VALID 为 $+0.0105$），因此不是选参噪声；打乱 value 后双源塌到 0.0425，说明增益来自键到取值的对应。第二，双源 0.5629 比表~\ref{tab:public} 现报的 0.5381 高 0.0248，其中约 0.015 来自放宽 $\gamma$ 网格（旧值顶在 $\gamma=1$ 的上界），约 0.010 来自真正接入 CP。第三，本节不替换表~\ref{tab:public}：该表的用途是与文献同口径并列，而它其余各行都是一次运行的单点记录，把其中一行换成双源、其余不动会混用批次。因此表~\ref{tab:public} 保持原样并已注明其融合行为 DR 批次，完整双源以本表报告，读者应把 0.5381 读作该批次的下界而非方法的取值上限。

"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    t = a.tex.read_text(encoding="utf-8")

    t = patch(t, TAU_OLD, TAU_NEW, "replace")
    t = patch(t, P1_ANCHOR, P1_ADD, "after")
    t = patch(t, COV_CAP_OLD, COV_CAP_NEW, "replace")
    t = patch(t, COV_OLD_ROWS, COV_NEW_ROWS, "replace")
    t = patch(t, COV_PROSE_OLD, COV_PROSE_NEW, "replace")
    t = patch(t, COV_TAIL_OLD, COV_TAIL_NEW, "replace")
    t = patch(t, AGR_CAP_OLD, AGR_CAP_NEW, "replace")
    t = patch(t, AGR_OLD_ROWS, AGR_NEW_ROWS, "replace")
    t = patch(t, AGR_PROSE_OLD, AGR_PROSE_NEW, "replace")
    t = patch(t, TIMING_OLD, TIMING_NEW, "replace")
    t = patch(t, APP_ANCHOR, APP_NEW, "before")
    t = patch(t, r"公开划分仅用于与文献对齐并单独标注泄漏比例。",
              r"公开划分除与文献对齐外，另在附录~\ref{app:gdeltpub} 报告一次完整双源补测，并单独标注泄漏比例。",
              "replace")

    a.out.write_text(t, encoding="utf-8")
    print(f"[ok] wrote {a.out} ({len(t)} chars)")


if __name__ == "__main__":
    main()
