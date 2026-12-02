"""Round-3 revisions requested after the r2 PDF review.

1. ``tab:gamma`` is a superseded narrow-grid batch: move it to the appendix as an
   explicitly historical diagnostic, and drive section 6.4 from ``tab:gammawide``.
   Section 6.3 also still quotes ICEWS05-15/TeRDy at gamma=0.75 while the frozen
   configuration table says 0.3.
2. Tighten the seed claim: three seeds support *direction* agreement, not
   effect-size stability; the six seed0 intervals are nominal 95% paired
   intervals under the stated comparison, without multiplicity correction.
3. Soften the joint-grid conclusion: an interior single-source optimum rules out
   truncation of that channel only, and a joint optimum that moves with the
   candidate set does not prove "not converged". Report the VALID-optimal
   configuration under the given budget and claim nothing global.
4. Promote the three-seed summary into the main results section.

Every replacement asserts ``count(old) == 1`` so a silently mismatched anchor
aborts the build instead of producing a half-patched manuscript.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def sub1(text: str, old: str, new: str, tag: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"[abort] {tag}: anchor found {n} times, expected 1\n{old[:120]}")
    return text.replace(old, new)


# --------------------------------------------------------------------------- #
# (1) the old VALID gamma scan is a historical diagnostic
# --------------------------------------------------------------------------- #
def cut_gamma_table(text: str) -> tuple[str, str]:
    cap = "\\caption{扩展 DR 强度的验证扫描。"
    i = text.find(cap)
    if i < 0:
        raise SystemExit("[abort] tab:gamma caption not found")
    start = text.rfind("\\begin{table*}", 0, i)
    end = text.find("\\end{table*}", i)
    if start < 0 or end < i:
        raise SystemExit("[abort] tab:gamma block bounds not found")
    end += len("\\end{table*}")
    block = text[start:end]
    return text[:start] + text[end:], block


def rehouse_gamma_table(text: str, block: str) -> str:
    old_cap = ("\\caption{扩展 DR 强度的验证扫描。该表是 VALID 汇总，"
               "不用于按 TEST 选参，也不代表双源联合系数。}")
    new_cap = ("\\caption{旧诊断批次的 DR 强度验证扫描（历史对照，非最终配置）。"
               "该批使用窄网格：GDELT 两行的最优点 20 与 12 已被表~\\ref{tab:gammawide} "
               "的宽网格结果取代（两骨干均为 10），ICEWS 两行与最终配置一致。"
               "此表只保留批次身份，不用于选参，也不参与主表比较。}")
    block = sub1(block, old_cap, new_cap, "tab:gamma caption")
    anchor = "\\section{仍需补齐的证据}"
    if text.count(anchor) != 1:
        raise SystemExit("[abort] appendix section anchor not unique")
    intro = ("\\paragraph{旧批次的单源强度扫描（历史对照）。}"
             "下表来自修复前的窄网格批次，列出当时记录的 GDELT 与 ICEWS "
             "单源强度最优点；GDELT 两行的 20 与 12 已被宽网格结果取代，"
             "故本表不用于任何选参或比较。\n\n")
    return text.replace(anchor, intro + block + "\n\n" + anchor)


INJECT_OLD = (
    "最终 TEST 主表生成前，先在 VALID-1 扩展强度候选并保留 evidence-only 对照，随后锁定配置。"
    "表~\\ref{tab:gamma} 显示 GDELT 两骨干的 DR 扫描最优点从旧上界 1 移到 20 和 12 附近，"
    "而 ICEWS05-15/TCompoundE 为 3，ICEWS14/TeRDy 为 0.2。GDELT 的 DR 峰值接近纯检索，"
    "提示检索主导排序；ICEWS 的内点最优则说明保留骨干信息有益。纯检索强于某个有限强度点，"
    "只能说明该点不如证据单独排序，不能仅据此认定搜索必然截断。"
)

INJECT_NEW = (
    "最终 TEST 主表生成前，先在干净 VALID-1 上把单源强度扩展到 $g_{DR}=320$ 并保留 "
    "evidence-only 对照，随后锁定配置。表~\\ref{tab:gammawide} 显示 GDELT 两骨干的 DR 单源峰值"
    "都落在 $g_{DR}=10$ 的内部极值（TeRDy 为 0.3810，TCompoundE 为 0.3822），旧网格上界 40 处的"
    "取值已略低于峰值，因此“单源检索被旧搜索上界截断”的疑问可以在单源层面排除。"
    "ICEWS05-15/TCompoundE 的最优点为 3、ICEWS14/TeRDy 为 0.2，同样位于网格内部。"
    "GDELT 的 DR 峰值接近纯检索，提示检索主导排序；ICEWS 的内点最优则说明保留骨干信息有益。"
    "这一结论只覆盖单源通路，不涉及联合搜索是否充分。"
)

DISCARD_OLD = (
    "独立单源扫描与双源联合搜索回答不同问题。早期 GDELT/TeRDy 的双源减 DR 约为 0.017191，"
    "在扩展单源强度后已缩小；最终比较应使用表~\\ref{tab:clean} 的完整单源。"
    "联合候选网格及其边界状态应单独归档，单源出现平台不能证明联合搜索也充分。"
    "选点的目标为 VALID-1；实际并列键和过滤答案来源的核查见附录。"
)

DISCARD_NEW = (
    "单源扫描与联合搜索回答不同问题，二者不能互相替代。单源最优点落在网格内部，"
    "只说明该通路没有被搜索边界限制，不证明联合搜索已经充分；反过来，联合最优点随候选集合"
    "扩大而上移，也不自动意味着“最优强度尚未收敛”。本稿报告的联合系数是给定搜索预算下、"
    "在干净 VALID-1 上选出的验证最优配置（表~\\ref{tab:finalconfig}），不主张它是全局最优。"
    "联合候选由候选文件逐项记录，不保证构成完整笛卡尔积；若继续扩大预算，最优点可能再次移动，"
    "但本稿不以扩大网格作为结论。选点的目标为 VALID-1；实际并列键和过滤答案来源的核查见附录。"
)

GAMMA_063_OLD = ("例如 ICEWS14/TeRDy 为 0.20，而 ICEWS05-15/TeRDy 为 0.75。")
GAMMA_063_NEW = ("例如 ICEWS14/TeRDy 的单源 DR 强度为 0.2，而 ICEWS05-15/TeRDy 为 0.3"
                 "（最终配置见表~\\ref{tab:finalconfig}）。")


# --------------------------------------------------------------------------- #
# (2) tighten the seed claim; (3) soften the grid claim
# --------------------------------------------------------------------------- #
SEED_CLOSE_OLD = "六个种子运行的配对区间均不含零。"
SEED_CLOSE_NEW = ("六个种子运行的名义 95\\% 配对区间均不含零；该区间对应“双源减验证集选定单源”"
                  "这一指定比较，未做多重比较校正。")

LEAD_OLD = (
    "ICEWS14/TeRDy 增量为 0.000765，其 95\\% 配对区间为 $[+0.000008,+0.001507]$，"
    "下界贴近零，只能算边际；ICEWS05-15/TeRDy 为 0.001673（$[+0.001068,+0.002256]$），"
    "效应较小但区间不含零；GDELT 与 ICEWS05-15/TCompoundE 的增量较大。"
    "六个比较的 95\\% 配对区间都为正。"
)
LEAD_NEW = (
    "增量依组合而异：GDELT 两行与 ICEWS05-15/TCompoundE 较大，ICEWS05-15/TeRDy 为 0.001673"
    "（$[+0.001068,+0.002256]$），ICEWS14/TeRDy 最小（0.000765，"
    "$[+0.000008,+0.001507]$），只能算边际。六个比较的名义 95\\% 配对区间都为正，"
    "但区间宽度与效应大小相差一个量级，不能据此认为各组合的互补程度相同。"
)

CI_NOMINAL_OLD = "六个比较的区间在 95\\% 水平上为正；需要强调"
CI_NOMINAL_NEW = ("六个比较的名义 95\\% 配对区间均为正（未做多重比较校正）；需要强调")

GRID_LIMIT_OLD = (
    "GDELT 的主要增益来自检索通道；扩展网格把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，"
    "旧网格上界 40 处已低于峰值，但联合系数在 TCompoundE 上仍随网格上探继续上移，"
    "说明最优融合强度尚未收敛，对骨干贡献的解释应保持谨慎。"
)
GRID_LIMIT_NEW = (
    "GDELT 的主要增益来自检索通道；扩展网格把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，"
    "旧网格上界 40 处已低于峰值。联合系数在 TCompoundE 上随候选集合扩大而上移，"
    "故本稿只报告给定搜索预算下的验证最优配置，不主张全局最优，对骨干贡献的解释应保持谨慎。"
)

GRID_GAP_OLD = (
    "GDELT 的检索通道在扩展网格上把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，"
    "旧网格上界 40 处已低于峰值；但联合系数在 TCompoundE 上仍随网格上探继续上移，"
    "说明最优融合强度尚未收敛。把网格上探到 $g_{DR}=320$ 的结果见~\\ref{tab:gammawide}，"
    "那里同时给出越过旧上界后验证 MRR 是否继续上升。"
)
GRID_GAP_NEW = (
    "GDELT 的检索通道在扩展网格上把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，"
    "旧网格上界 40 处已低于峰值（表~\\ref{tab:gammawide}）；联合候选不是完整笛卡尔积，"
    "联合最优系数会随候选集合变化，因此本稿只报告给定搜索预算下的验证最优配置，"
    "不主张全局最优，也不以继续扩大网格作为结论。"
)

CONCLUSION_OLD = (
    "四个组合的三个种子点估计同号，故这两个数据集上的结论不依赖单一训练种子。"
)
CONCLUSION_NEW = (
    "三种子结果支持增益方向的一致性，但效应大小依组合而异；"
    "ICEWS14/TeRDy 的平均额外收益仅 $+0.000289\\pm0.000412$，"
    "不能据此声称稳健的实际改进。"
)

CONCL_GRID_OLD = (
    "GDELT D-clean 全量复核在 504,718 个测试方向上方向一致，"
    "其中 TCompoundE 行由主表所用锁定配置重跑得到。"
)
CONCL_GRID_NEW = (
    "GDELT D-clean 全量复核在 504,718 个测试方向上方向一致（seed0 点估计），"
    "其中 TCompoundE 行由主表所用锁定配置重跑得到。各组合的效应大小差异明显，"
    "联合系数是给定搜索预算下的验证最优配置。"
)


# --------------------------------------------------------------------------- #
# (4) three-seed summary belongs in the main results section
# --------------------------------------------------------------------------- #
SEEDGAIN_LEAD = (
    "\\paragraph{三种子方向一致性。}为判断主结论是否依赖单一训练种子，"
    "每个组合都补跑了同一骨干的三个独立训练种子，并在各自 seed 的干净验证集上独立选点。"
    "表~\\ref{tab:seedgain} 汇总逐种子的增益均值、样本标准差与取值范围："
    "18 个种子运行的 $\\Delta_{single}$ 点估计全部为正，方向一致；"
    "但效应大小依组合而异——ICEWS14/TeRDy 的平均额外收益仅 $+0.000289$，"
    "其三个 seed 的点估计为 $+0.000040$ 至 $+0.000765$，不足以支撑“稳健的实际改进”；"
    "ICEWS05-15/TCompoundE 为 $+0.009017\\pm0.000224$，是唯一在三个种子上都接近两位小数增益的组合。"
    "逐种子五臂明细见表~\\ref{tab:seedicews} 与表~\\ref{tab:seedarms}。"
    "因此这里支持的是增益方向的一致性，而不是各组合效应量的稳定性。\n\n"
)


def insert_seedgain(text: str, rows: Path) -> str:
    p = rows / "tab_seedgain.tex"
    if not p.exists():
        print("[skip] tab:seedgain (rows file missing)")
        return text
    body = p.read_text(encoding="utf-8").lstrip("\ufeff").rstrip("\n")
    il = [ln for ln in body.split("\n") if ln.strip()]
    if len(il) != 6:
        raise SystemExit(f"[abort] tab_seedgain.tex has {len(il)} rows, expected 6")
    table = (
        "\\begin{table*}[t]\\centering\\small\n"
        "\\caption{三种子增益汇总。每个组合为同一骨干的三个独立训练种子（GDELT 为固定 "
        "D-clean 子样本 31,546 个方向，ICEWS 为全量测试）；"
        "$\\Delta_{single}$ 为双源减去该 seed 干净验证集选定的最佳单源，"
        "$\\Delta_{backbone}$ 为双源减去同 seed 骨干。均值为三个 seed 的算术平均，"
        "标准差为样本标准差。}\\label{tab:seedgain}\n"
        "\\sbox{\\dstablebox}{\\begin{tabular}{lrrrrrrrr}\n"
        "\\toprule\n"
        "组合 & 种子数 & 同号 & 均值 $\\Delta_{single}$ & 标准差 & 最小 & 最大 & "
        "均值 $\\Delta_{backbone}$ & 标准差 \\\\\n"
        "\\midrule\n"
        + "\n".join(il) + "\n"
        "\\bottomrule\\end{tabular}}\n"
        "\\ifdim\\wd\\dstablebox>\\textwidth\\resizebox{\\textwidth}{!}{\\usebox{\\dstablebox}}"
        "\\else\\usebox{\\dstablebox}\\fi\n"
        "\\end{table*}\n"
    )
    anchor = "\\subsection{第二骨干：TCompoundE}"
    if text.count(anchor) != 1:
        raise SystemExit("[abort] tab:seedgain insertion anchor not unique")
    return text.replace(anchor, SEEDGAIN_LEAD + table + "\n" + anchor)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    text = args.tex.read_text(encoding="utf-8")
    if text.count("\\label{tab:gamma}") != 1:
        raise SystemExit("[abort] tab:gamma label not unique")

    text, block = cut_gamma_table(text)
    text = rehouse_gamma_table(text, block)
    print("[patch] tab:gamma moved to appendix as a historical diagnostic")

    text = sub1(text, INJECT_OLD, INJECT_NEW, "section 6.4 lead")
    print("[patch] section 6.4 now driven by tab:gammawide")

    text = sub1(text, DISCARD_OLD, DISCARD_NEW, "section 6.4 closing")
    print("[patch] joint-grid conclusion softened to budget-scoped wording")

    text = sub1(text, GAMMA_063_OLD, GAMMA_063_NEW, "section 6.3 gamma")
    print("[patch] section 6.3 gamma synced with tab:finalconfig")

    text = sub1(text, SEED_CLOSE_OLD, SEED_CLOSE_NEW, "seed interval qualifier")
    text = sub1(text, LEAD_OLD, LEAD_NEW, "main-table last column prose")
    text = sub1(text, CI_NOMINAL_OLD, CI_NOMINAL_NEW, "nominal CI qualifier")
    print("[patch] seed intervals marked nominal; effect-size spread stated")

    text = sub1(text, GRID_LIMIT_OLD, GRID_LIMIT_NEW, "limitation grid claim")
    text = sub1(text, GRID_GAP_OLD, GRID_GAP_NEW, "gap section grid claim")
    text = sub1(text, CONCLUSION_OLD, CONCLUSION_NEW, "seed scope in limitation")
    text = sub1(text, CONCL_GRID_OLD, CONCL_GRID_NEW, "conclusion grid claim")
    print("[patch] grid and seed-scope claims tightened in limitation/gap/conclusion")

    text = insert_seedgain(text, args.rows)
    print("[patch] tab:seedgain inserted after the D-clean full-eval note")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[out] {args.out} ({len(text):,} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
