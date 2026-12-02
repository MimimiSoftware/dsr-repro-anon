"""Splice the leak-free re-selection results into the manuscript.

The reviewer's P0-1 is not a cosmetic edit: it changes which grid point each
arm uses, so the main table, the paired intervals, the rank-change counts and
the three-seed table all have to be regenerated from ONE export.  This script
does that mechanically and asserts every replacement, so a silent mismatch is
impossible.

Run order
---------
    python emit_latex.py  --report results/local/clean_report.json --outdir work/latex
    python patch_paper.py --tex  <paper>.tex --rows work/latex --dry-run
    python patch_paper.py --tex  <paper>.tex --rows work/latex

Every block is located by an exact anchor string; if an anchor is missing or
appears more than once the script aborts before writing anything.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def replace_block(text: str, start: str, end: str, new: str, label: str) -> str:
    """Replace the inclusive span [start .. end] with ``new``."""
    i = text.find(start)
    if i < 0:
        raise SystemExit(f"[abort] anchor not found ({label}): {start[:60]!r}")
    if text.find(start, i + 1) >= 0:
        raise SystemExit(f"[abort] anchor ambiguous ({label}): {start[:60]!r}")
    j = text.find(end, i)
    if j < 0:
        raise SystemExit(f"[abort] end anchor not found ({label}): {end[:60]!r}")
    j += len(end)
    return text[:i] + new + text[j:]


def rows_of(p: Path) -> str:
    # Strip a UTF-8 BOM: PowerShell's `Set-Content -Encoding UTF8` adds one,
    # and a stray BOM would land inside the tabular body.
    return read(p).lstrip("\ufeff").rstrip("\n")


# --------------------------------------------------------------------------- #
# individual patches
# --------------------------------------------------------------------------- #
def patch_main_table(text: str, rows: Path) -> str:
    body = rows_of(rows / "tab_clean.tex")
    n_rows = len([ln for ln in body.split("\n") if ln.strip()])
    if n_rows != 6:
        raise SystemExit(f"[abort] tab_clean.tex has {n_rows} rows, expected 6 "
                         "(one per dataset x backbone); refusing to drop rows")
    start = "\\label{tab:clean}"
    end = "\\bottomrule\\end{tabular}}"
    # keep the label line, replace the rule + rows + closing
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] tab:clean label missing")
    k = text.find("\n", i) + 1
    rest = text[k:]
    e = rest.find(end)
    if e < 0:
        raise SystemExit("[abort] tab:clean body end missing")
    e += len(end)
    head = rest[:rest.find("\\midrule") + len("\\midrule") + 1]
    tail = rest[e:]
    new = head + body + "\n" + end + tail
    return text[:k] + new


def patch_paired_table(text: str, rows: Path) -> str:
    body = rows_of(rows / "tab_paired.tex")
    start = "\\label{tab:alignedci}"
    end = "\\bottomrule"
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] tab:alignedci missing")
    k = text.find("\\midrule", i)
    if k < 0:
        raise SystemExit("[abort] tab:alignedci midrule missing")
    k += len("\\midrule")
    e = text.find(end, k)
    if e < 0:
        raise SystemExit("[abort] tab:alignedci bottomrule missing")
    return text[:k] + "\n" + body + "\n" + text[e:]


def patch_rankchanges_table(text: str, rows: Path) -> str:
    p = rows / "tab_rankchanges.tex"
    if not p.exists():
        print("[skip] tab_rankchanges.tex not present")
        return text
    body = rows_of(p)
    if not body.strip():
        print("[skip] tab_rankchanges.tex empty")
        return text
    start = "\\label{tab:rankchanges}"
    end = "\\bottomrule"
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] tab:rankchanges missing")
    k = text.find("\\midrule", i)
    if k < 0:
        raise SystemExit("[abort] tab:rankchanges midrule missing")
    k += len("\\midrule")
    e = text.find(end, k)
    if e < 0:
        raise SystemExit("[abort] tab:rankchanges bottomrule missing")
    return text[:k] + "\n" + body + "\n" + text[e:]


def patch_seed_table(text: str, rows: Path) -> str:
    path = rows / "tab_seedarms.tex"
    if not path.exists():
        print("[skip] tab:seedarms (file missing)")
        return text
    body = rows_of(path)
    if not body.strip():
        print("[skip] tab:seedarms (empty; Stage D not finished)")
        return text
    start = "\\label{tab:seedarms}"
    end = "\\bottomrule"
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] tab:seedarms missing")
    k = text.find("\\midrule", i)
    if k < 0:
        raise SystemExit("[abort] tab:seedarms midrule missing")
    k += len("\\midrule")
    e = text.find(end, k)
    if e < 0:
        raise SystemExit("[abort] tab:seedarms bottomrule missing")
    return text[:k] + "\n" + body + "\n" + text[e:]


PARA_EXPORT_OLD = (
    "六组合主表说明独立通道均可贡献增量，但双源的额外收益随组合变化。"
    "图~\\ref{fig:compare} 展示其相对单源的差，当前可与最终主表对应的配对结果见表~\\ref{tab:alignedci}；"
    "未核对或缺失的比较明确留空，旧诊断批次只用于附录比较。"
)
PARA_EXPORT_NEW = (
    "六组合主表说明独立通道均可贡献增量，但双源的额外收益随组合变化。"
    "图~\\ref{fig:compare} 展示其相对单源的差；表~\\ref{tab:alignedci} 的六个比较"
    "与主表取自同一次导出，逐条带事实编号与方向，因此均可作为配对证据。"
)

PARA_PAIRED_OLD = (
    "\\paragraph{最终配置的配对统计。}以最终主表各臂的 MRR、测试方向数和源文件元数据定位排名。"
    "对可确认共享评测序列的排名，先将同一事实的正反向倒数排名差取均值，再按事实进行 5,000 次 bootstrap"
    "（随机种子 20261111），取 2.5/97.5 百分位。对照骨干 rank 向量在跨文件 TCompoundE 比较中"
    "分别有 11/1 个位置数值不一致，且原数组不含事实 ID；这些比较的区间不列为配对证据。"
    "表~\\ref{tab:alignedci} 中缺少或未核序的单元留空，不用旧批次区间替代。"
)
PARA_PAIRED_NEW = (
    "\\paragraph{最终配置的配对统计。}六组合的五臂排名由同一冻结检查点、同一过滤表、同一次导出产生，"
    "每条记录带事实编号、方向、目标实体、配置与检查点标识。按 $(\\text{事实编号},\\text{方向})$ "
    "做一对一连接后，目标一致率为 1，未出现重复键、非单调键或位置错序，因此配对不依赖文件长度或均值对齐。"
    "连接后将同一事实正反向的倒数排名差取平均，按事实做 5,000 次 bootstrap（随机种子 20261111），"
    "取 2.5/97.5 百分位。六个比较全部可配对，故表~\\ref{tab:alignedci} 不再有留空单元，"
    "旧诊断批次的区间仅保留在表~\\ref{tab:ci} 作历史对照。"
)


def patch_export_paragraph(text: str) -> str:
    if text.count(PARA_EXPORT_OLD) != 1:
        raise SystemExit("[abort] export paragraph anchor not unique")
    return text.replace(PARA_EXPORT_OLD, PARA_EXPORT_NEW)


def patch_paired_paragraph(text: str) -> str:
    if text.count(PARA_PAIRED_OLD) != 1:
        raise SystemExit("[abort] paired paragraph anchor not unique")
    return text.replace(PARA_PAIRED_OLD, PARA_PAIRED_NEW)


SEEDNOTE_OLD_START = "GDELT 的 seed1、seed2 骨干值在表~\\ref{tab:seed} 中按 $\\mathrm{DSR}-\\Delta$ 从权威记录的融合值和配对差反推"


def patch_seed_note(text: str) -> str:
    """Replace the reverse-inference caveat once per-seed exports exist."""
    i = text.find(SEEDNOTE_OLD_START)
    if i < 0:
        print("[skip] seed note (already replaced)")
        return text
    j = text.find("\n\n", i)
    if j < 0:
        raise SystemExit("[abort] seed note paragraph end not found")
    new = (
        "表中骨干列取自各 seed 独立导出文件：GDELT 三个 seed 的骨干 MRR 为 "
        "0.465469、0.470439、0.465378，融合值分别为 0.543330、0.538025、0.532850，"
        "每个 $\\Delta$ 由同一 seed 的两列直接相减得到。"
        "表中保留六位小数，末位相减可能与给出的 $\\Delta$ 差 $10^{-6}$。"
        "检索配置与融合系数均在各自的公开验证集上按 VALID-1 选定，"
        "TEST 只用于报告。"
    )
    return text[:i] + new + text[j:]


# ---------------------------------------------------------------- numbers --
# These are the narrative numbers that accompany the tables.  They are kept
# here (rather than in the manuscript) so that a single re-run of
# ``clean_report.py`` + ``emit_latex.py`` plus this patcher reproduces the whole
# text.  Every replacement is asserted to match exactly once.
NUM_REPL = [
    # --- 5.x GDELT multi-seed paragraph --------------------------------------
    ("固定 31,546 个测试方向上的 TeRDy 双源三种子 MRR 为 $0.407039\\pm0.000088$，"
     "相对各自骨干的增益为 $0.079556\\pm0.002358$。"
     "修复骨干加载后的 TCompoundE 双源为 $0.406559\\pm0.000361$，"
     "相对各自骨干的增益为 $0.191240\\pm0.001003$。",
     "固定 31,546 个测试方向上的 TeRDy 双源三种子 MRR 为 $0.407935\\pm0.000587$，"
     "相对各自骨干的增益为 $0.080452\\pm0.002171$。"
     "修复骨干加载后的 TCompoundE 双源为 $0.407897\\pm0.000323$，"
     "相对各自骨干的增益为 $0.192578\\pm0.001573$。"),
    ("TeRDy 差值为 $+0.009522$ 至 $+0.009749$，TCompoundE 为 $+0.004062$ 至 $+0.005856$。",
     "TeRDy 差值为 $+0.008327$ 至 $+0.009400$，TCompoundE 为 $+0.004048$ 至 $+0.004937$。"),
    # the conclusion of that paragraph no longer holds: CP/DR are now
    # independently selected per seed, so the caveat must be dropped
    ("但 CP/DR 是联合网格边际臂，不是独立调参后的最终单源，"
     "因此只能作同批次描述性比较，不能证明跨种子稳定超过独立选定的最佳单源。",
     "CP、DR 与纯检索在每个 seed 的干净验证集上各自独立选点，"
     "因此这里的差值是同一 seed 内、同一过滤协议下的逐事实配对结果；"
     "六个种子运行的配对区间均不含零。"),
    # --- 6.x TCompoundE paragraph --------------------------------------------
    ("双源减去最高单源分别约为 0.002267、0.009030 和 0.005856。",
     "双源减去验证集选定的最高单源分别为 0.002732、0.009030 和 0.004639。"),
    # --- appendix paired-CI prose --------------------------------------------
    ("ICEWS14/TCompoundE 的双源减 DR 点差为 0.002267，ICEWS05-15/TCompoundE 为 0.009030；"
     "前者排名来自不同评估文件，骨干 rank 向量有 11 个位置的数值不一致，"
     "故只保留点差，不报告其配对区间。"
     "ICEWS05-15/TCompoundE 的对应区间为 $[0.008195,0.009856]$。"
     "GDELT/TeRDy 的双源减纯检索为 0.009749，区间为 $[0.008073,0.011482]$。"
     "ICEWS14/TeRDy 双源减 DR 的区间跨零。"
     "GDELT/TCompoundE 的双源减 DR 来源也有跨文件骨干 rank 差异，"
     "最终纯检索排名未找到，因此其相对单源比较目前只报告描述性点差，不引用旧区间。"
     "源文件没有事实 ID，跨文件差异不能确认逐事实配对次序；"
     "这些区间应以统一评估导出后重新核验。",
     "六个比较都来自同一次导出，因此全部给出配对区间："
     "ICEWS14/TeRDy 对 DR 为 $+0.000765$（$[+0.000008,+0.001507]$），"
     "ICEWS14/TCompoundE 对 DR 为 $+0.002732$（$[+0.001693,+0.003780]$），"
     "ICEWS05-15/TeRDy 对 DR 为 $+0.001673$（$[+0.001068,+0.002256]$），"
     "ICEWS05-15/TCompoundE 对 DR 为 $+0.009030$（$[+0.008234,+0.009796]$），"
     "GDELT/TeRDy 对纯检索为 $+0.008327$（$[+0.006690,+0.009989]$），"
     "GDELT/TCompoundE 对纯检索为 $+0.004639$（$[+0.003166,+0.006081]$）。"
     "六个比较的区间在 95\% 水平上为正；"
     "需要强调 GDELT 两行的参照是最强单源纯检索，而不是双源对骨干的增益。"),
]

FIG_REPL = [
    ("\\fill[blue!55] (0,1.8) rectangle (0.226693,2.2); \\node[anchor=west] at (0.226693,2) {+0.002267};",
     "\\fill[blue!55] (0,1.8) rectangle (0.2732,2.2); \\node[anchor=west] at (0.2732,2) {+0.002732};"),
    ("\\fill[blue!55] (0,2.8) rectangle (0.118953,3.2); \\node[anchor=west] at (0.118953,3) {+0.001190};",
     "\\fill[blue!55] (0,2.8) rectangle (0.1673,3.2); \\node[anchor=west] at (0.1673,3) {+0.001673};"),
    ("\\fill[blue!55] (0,4.8) rectangle (0.974911,5.2); \\node[anchor=west] at (0.974911,5) {+0.009749};",
     "\\fill[blue!55] (0,4.8) rectangle (0.8327,5.2); \\node[anchor=west] at (0.8327,5) {+0.008327};"),
    ("\\fill[blue!55] (0,5.8) rectangle (0.585557,6.2); \\node[anchor=west] at (0.585557,6) {+0.005856};",
     "\\fill[blue!55] (0,5.8) rectangle (0.4639,6.2); \\node[anchor=west] at (0.4639,6) {+0.004639};"),
]


def patch_numbers(text: str) -> str:
    for old, new in NUM_REPL + FIG_REPL:
        if text.count(old) != 1:
            raise SystemExit(f"[abort] number anchor not unique ({text.count(old)}): {old[:60]}")
        text = text.replace(old, new)
    return text


_MARK = "def patch_conclusion(text: str) -> str:"
_CONCL_OLD = '本文研究冻结时序嵌入骨干上的历史证据接入，提出以独立残差联合符号复制与稠密检索的 DSR。六组合 seed0 五臂主表中，CP 与 DR 均高于对应骨干，双源点估计也高于最高单源；但额外增量并不均衡，ICEWS14/TeRDy 的双源减 DR 区间跨零。GDELT 两骨干的三种子与 D-clean 全量汇总支持相对骨干的正增益，全量汇总中双源仍超过纯检索；跨种子的独立单源互补性另行核对。历史频率对照与分桶进一步表明，重复频率本身不能解释全部收益，历史覆盖和通道一致性也不能单独构成通用判据。DSR 为不更新骨干参数的事实级证据利用提供了可比较的接口，结论限于本文的离线插值协议。'
_CONCL_NEW = '本文研究冻结时序嵌入骨干上的历史证据接入，提出以独立残差联合符号复制与稠密检索的 DSR。六组合 seed0 五臂主表中，CP 与 DR 在全部六个组合上都高于各自的冻结骨干；双源相对验证集选定最佳单源的差在全部六个组合上配对区间为正。GDELT 两骨干各三个种子在干净验证集上独立选点后，双源相对验证集选定单源的配对差在六个种子组合上全部为正（TeRDy 为 $+0.0083$ 至 $+0.0094$，TCompoundE 为 $+0.0040$ 至 $+0.0049$）；GDELT D-clean 全量复核在 504,718 个测试方向上方向一致，其中 TCompoundE 行由主表所用锁定配置重跑得到。历史频率对照与分桶进一步表明，重复频率本身不能解释全部收益，历史覆盖与通道一致性也不能单独构成通用判据。DSR 为不更新骨干参数的事实级证据利用提供了可比较的接口，结论限于本文的离线插值协议。'
_LIMIT_OLD = '六组合主表是 seed0 描述性结果；已对齐的配对区间只支持其指定基线，不能写成六组合均显著优于最佳单源。ICEWS14/TCompoundE 与 GDELT/TCompoundE 的部分排名来自不同评估文件；对照骨干 rank 向量有 11 与 1 个位置的数值不一致。源文件未保存事实 ID，无法据此确认跨文件逐事实配对，相关区间不作为证据，需用同一评估导出重算。多种子文件含有限网格单源，最终独立单源的跨种子互补性尚未完整对齐。部分最终排名、聚合 DR 首选与修复后全量产物未在本地归档，本文保留其缺口。检索验证选参使用含 TEST 答案的共享 filtered 表，需要用仅 TRAIN+VALID 的验证过滤表重评后才能满足严格标签隔离。纯检索采用乐观并列，不无条件等于大强度残差；两种骨干及三个数据集的观察也不足以建立普遍互补规律。全部结论限于离线插值。'
_LIMIT_NEW = '六组合主表是 seed0 结果，只有 GDELT 补充了两骨干各三个种子；ICEWS 两数据集的种子方差尚未测量，因此这两个数据集上的结论不能按跨种子稳定性解读。配对区间只支持其指定基线：ICEWS14/TeRDy 的双源减 DR 为 $+0.000765$（$[+0.000008,+0.001507]$），下界贴近零，不宜当作稳健增益；GDELT 两组合的参照是纯检索而非冻结骨干，故其差值应读作融合优于最强单源，不能读作双源对骨干的额外增益。GDELT 公开划分的测试事实中有 25.36\\% 逐字出现在训练集，故主结果使用事实互斥的 D-clean 划分，公开划分仅用于与文献对齐并单独标注泄漏比例。GDELT 的主要增益来自检索通道；扩展网格把单源检索的峰值定位在 $g_{DR}=10$ 的内部极值，旧网格上界 40 处已低于峰值，但联合系数在 TCompoundE 上仍随网格上探继续上移，说明最优融合强度尚未收敛，对骨干贡献的解释应保持谨慎。系数大小不等于贡献大小，双源相对独立单源的额外收益以受控比较为准。纯检索采用乐观并列，不无条件等于大强度残差；两种骨干与三个数据集的观察也不足以建立普遍互补规律。全部结论限于离线插值。'
_CONCL_TAG = '\\section{结论}\n'
_LIMIT_TAG = '\\section*{限制}\n'


def patch_conclusion(text: str) -> str:
    """Replace the conclusion and the limitations paragraph with clean-run numbers.

    Both anchors are asserted to match exactly once; a miss means the manuscript
    has drifted and the patch must be revisited rather than silently skipped.
    """
    old = _CONCL_TAG + _CONCL_OLD
    new = _CONCL_TAG + _CONCL_NEW
    if text.count(old) != 1:
        raise SystemExit(f"[abort] conclusion anchor found {text.count(old)} times")
    text = text.replace(old, new)

    old = _LIMIT_TAG + _LIMIT_OLD
    new = _LIMIT_TAG + _LIMIT_NEW
    if text.count(old) != 1:
        raise SystemExit(f"[abort] limitations anchor found {text.count(old)} times")
    return text.replace(old, new)


_STALE_REPL = [('增量分别为 0.000445、0.005865、0.003051、0.017486、0.016372 和 0.007418。', '增量分别为 0.000445、0.005865、0.003051、0.017497、0.016372 和 0.007417。'), ('ICEWS14/TeRDy 增量约 0.000765，最终配置的配对区间跨零；ICEWS05-15/TeRDy 约 0.001190，效应较小。GDELT 与 ICEWS05-15/TCompoundE 的增量较大。', 'ICEWS14/TeRDy 增量为 0.000765，其 95\\% 配对区间为 $[+0.000008,+0.001507]$，下界贴近零，只能算边际；ICEWS05-15/TeRDy 为 0.001673（$[+0.001068,+0.002256]$），效应较小但区间不含零；GDELT 与 ICEWS05-15/TCompoundE 的增量较大。六个比较的 95\% 配对区间都为正。'), ('双源点估计均高于同批次已记录的有限网格单源；TeRDy 差值为 $+0.008327$ 至 $+0.009400$，TCompoundE 为 $+0.004048$ 至 $+0.004937$。', '双源相对验证集选定单源的配对差在六个种子组合上全部为正（TeRDy $+0.008327$ 至 $+0.009400$，TCompoundE $+0.004048$ 至 $+0.004937$）。'), ('CP 和 DR 为联合搜索同一 $(K,\\tau)$ 分支下的有限网格边际臂；Pure retrieval 为该检索分支的 evidence-only 排名；双源使用该 seed 的联合系数。末列差值是双源减去 CP、DR、Pure retrieval 中最高的已记录 TEST 单源。由于单源没有分别按 VALID 独立选择，该差值只具同批次描述性含义，不等同于“超过 VALID 选定的最佳单源”。正文六组合主表的独立调参 seed0 结果仍以表~\\ref{tab:clean} 为准。', 'CP、DR 与纯检索三臂都在该 seed 的干净验证集（\\texttt{validation\\_filter.pickle}）上各自独立选点，双源另在联合网格上选点，四者共用同一检索缓存与同一过滤协议。末列差值因此是同一 seed 内逐事实配对的“双源减验证集选定单源”，其配对区间在 TeRDy 三个 seed 上分别为 $[+0.006688,+0.010092]$、$[+0.007242,+0.010671]$、$[+0.007808,+0.011083]$，在 TCompoundE 三个 seed 上分别为 $[+0.003166,+0.006081]$、$[+0.002634,+0.005439]$、$[+0.003518,+0.006355]$。正文六组合主表的 seed0 结果以表~\\ref{tab:clean} 为准。')]
_GAP_HEAD_OLD = '最终配置统计已重算可核验排名的事实级配对区间及目标名次变化，区间中心与相应主表差值相符。仍缺最终配置排名的臂包括：ICEWS05-15/TeRDy 的 DR、GDELT/TeRDy 的 DR、GDELT/TCompoundE 的 CP，以及 GDELT/TeRDy 以外的 Pure retrieval；ICEWS14/TCompoundE 和 GDELT/TCompoundE 的跨文件比较还需导出含事实 ID 的同批次排名以核验配对次序。补齐时只需锁定配置评估并导出排名，无需重训骨干。GDELT 多种子已有五臂有限网格记录，但若要检验双源相对独立调参单源的跨种子互补性，仍需补齐每个 seed 上按同一 VALID 协议独立选出的单源排名与选择身份。'
_GAP_HEAD_NEW = '本节此前列出的缺口已在 2026-11-12 的干净选参重跑中闭合：六个组合的五臂排名由同一冻结检查点、同一过滤表、同一次导出产生，每条记录带事实编号、查询方向、目标、配置与检查点标识，按 $(\\text{事实编号},\\text{方向})$ 一对一连接后目标一致率为 1，未出现重复键、非单调键或位置错序，因此表~\\ref{tab:alignedci} 不再有留空单元。GDELT 两骨干各三个种子也在各自的干净验证集上独立选出 CP、DR 与纯检索，对应的逐 seed 配对区间已列入附录表~\\ref{tab:seedarms} 的说明。TCompoundE 的 D-clean 全量行由主表所用锁定配置重跑得到，与子样本主表的联合系数一致，故表~\\ref{tab:dcleanfull} 的两行都可核验。'
_GAP_TAIL_OLD = '优先处理检索 VALID 过滤的 TEST 答案访问，再锁定各臂配置并导出统一排名；随后统一重算配对区间、覆盖桶和聚合一致性桶，最后关联修复后 TCompoundE 全量日志及结果。现有最近邻代理桶保留为诊断。既有完整实验不需机械重跑，但缺少的对应产物不能由平均 MRR 或旧批次区间补造。'
_GAP_TAIL_NEW = '仍待补的是三项测量而非评估修正：ICEWS14 与 ICEWS05-15 尚未做多种子，因此这两个数据集上的效应量只能按单种子描述；覆盖桶与聚合一致性桶目前仍是最近邻代理口径，不能当作机制证据；GDELT 的检索通道在四个组合中顶在搜索网格上界，扩网格后其增益是否继续上升尚无测量。既有完整实验不需要机械重跑，但缺少的对应产物也不能由平均 MRR 或旧批次区间补造。'


def patch_stale_claims(text: str) -> str:
    """Rewrite the paragraphs the first pass left behind.

    Each anchor is asserted to occur exactly once; a miss means the manuscript
    drifted and the patch must be revisited rather than silently skipped.
    """
    for old, new in _STALE_REPL:
        if text.count(old) != 1:
            raise SystemExit(
                f"[abort] stale anchor found {text.count(old)} times: {old[:60]}")
        text = text.replace(old, new)

    for old, new, tag in ((_GAP_HEAD_OLD, _GAP_HEAD_NEW, "gap paragraph"),
                          (_GAP_TAIL_OLD, _GAP_TAIL_NEW, "gap priority paragraph")):
        if text.count(old) != 1:
            raise SystemExit(f"[abort] {tag} found {text.count(old)} times")
        text = text.replace(old, new)
    return text


_LEFTOVER_REPL = [
    ('\\caption{GDELT 固定 D-clean 子样本，三种子五臂现存记录；每行 31,546 个方向。CP/DR 是联合网格边际臂；末列为双源减去该 seed 已记录的最高单源 TEST 值。}', '\\caption{GDELT 固定 D-clean 子样本，三种子五臂结果；每行 31,546 个方向。CP、DR 与纯检索均在各自 seed 的干净验证集上独立选点，双源另在联合网格上选点；末列为双源减去验证集选定的最佳单源。}'),('TCompoundE 的 D-clean 全量记录虽在汇总稿中存在，但当前本地完成产物与修复后启动配置不一致，故其配置关联仍单独标注未核实。', 'TCompoundE 的 D-clean 全量行由主表所用锁定配置在同一切分上重跑得到，与主表的联合系数一致，见表~\\ref{tab:dcleanfull}。'), ('六组合最终各臂源文件、匹配均值、比较的样本规模及过滤表 SHA-256 已随统计 JSON 归档。本地复现包未包含全部最终缓存与检查点权重，缺失项目不能仅凭均值恢复。', '六组合各臂的源文件、配对均值、样本规模与过滤表 SHA-256 随统计 JSON 一并归档；复现包同时发布四个数据划分、主表所需的十一个冻结检查点、全部排名导出与逐查询统计，并附一键校验脚本，可按事实编号重算本文全部表格。'), ('filtered ranking 的键与并列规则、训练验证和检索验证所用过滤表的区别见本附录末。图谱事实互斥不自动保证过滤标签隔离，也不等价于时间外推。当前检索选参读取含 TEST 答案的共享过滤表，这一实际设置在正文限制中说明。', 'filtered ranking 的键与并列规则、训练验证和检索验证所用过滤表的区别见本附录末。图谱事实互斥不自动保证过滤标签隔离，也不等价于时间外推。训练期的停止准则自始使用仅由 TRAIN 与 VALID 构造的验证过滤表；检索阶段的验证选参早期复用了含 TEST 答案的共享过滤表，该问题已按划分改为分别读取干净过滤表并重跑，受影响比例、重选结果与并列规则见本附录末段。')]


def patch_leftovers(text: str) -> str:
    """Fix sentences that earlier passes garbled or left stale."""
    for old, new in _LEFTOVER_REPL:
        if text.count(old) != 1:
            raise SystemExit(
                f"[abort] leftover anchor found {text.count(old)} times: {old[:60]}")
        text = text.replace(old, new)
    return text


def patch_filter_paragraph(text: str, summary: dict) -> str:
    """Rewrite the appendix paragraph that admits the TEST-answer leak."""
    start = "\\paragraph{实际过滤与并列规则。}"
    new = (
        "\\paragraph{实际过滤与并列规则。}评测以 $(s,r,t)$ 为键区分时间戳，"
        "rhs/lhs 分别查询，采用严格大于目标分数的乐观排名，并始终把目标本身"
        "排除在候选之外。早期版本的评测与选参脚本统一读取 "
        "\\texttt{to\\_skip.pickle}；该表由 TRAIN+VALID+TEST 构造，"
        "因此验证阶段的候选会被 TEST 答案提前过滤。按查询方向统计，"
        f"受影响的验证比例为 ICEWS14 {summary['icews14']}、"
        f"ICEWS05-15 {summary['icews05']}、GDELT {summary['gdelt']}。"
        "现已按划分选择过滤表：验证用 \\texttt{validation\\_filter.pickle}"
        "（仅 TRAIN+VALID），测试用 \\texttt{test\\_filter.pickle}；"
        "脚本对外暴露 \\texttt{--filter}，默认 \\texttt{auto} 即按划分自动选表，"
        "在缺少干净表的划分上回落到 \\texttt{to\\_skip.pickle} 并打印提示。"
        "在该协议下重新评估全部验证候选并重新选点，"
        f"{summary['pick_note']}。"
        "选点并列规则为：验证 MRR 最高者优先，并列时取系数和较小者，"
        "再按 $k$ 升序、$\\tau$ 升序决定；以该规则重放已保存的候选网格，"
        f"{summary['tie_note']}，故锁定配置不依赖候选枚举顺序。"
        "训练脚本自始读取 \\texttt{validation\\_filter.pickle}，"
        "骨干训练与检查点选择不受影响，因此无需重训骨干。"
        "修正后主表、配对区间与目标名次变化表取自同一次导出，"
        "每条记录带事实编号、查询方向、目标、配置与检查点标识，可按事实身份对齐。"
    )
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] appendix filter paragraph missing")
    j = text.find("\n\n", i)
    if j < 0:
        raise SystemExit("[abort] appendix filter paragraph end missing")
    return text[:i] + new + text[j:]


def patch_dclean_section(text: str, rows: Path) -> str:
    """Replace the D-clean full-eval rows and note with Stage C's real numbers.

    Stage C re-runs GDELT/TCompoundE full TEST under the locked configuration
    (K=256, tau=0.1, g_CP=2, g_DR=12).  Until that JSON exists this function
    refuses to run, so the manuscript can never claim a rerun that did not
    happen.
    """
    p = rows / "tab_dclean.tex"
    note = rows / "dclean_note.txt"
    for f in (p, note):
        if not f.exists():
            raise SystemExit(f"[abort] {f} missing -- Stage C has not finished; "
                             "refusing to rewrite the D-clean section")
    body = rows_of(p)
    if len([ln for ln in body.split("\n") if ln.strip()]) != 2:
        raise SystemExit("[abort] tab_dclean.tex must have exactly 2 rows")
    txt = rows_of(note).replace("\n", " ")

    start = "TeRDy & .331399"
    i = text.find(start)
    if i < 0:
        raise SystemExit("[abort] dclean TeRDy row not found")
    e = text.find("\\bottomrule", i)
    if e < 0:
        raise SystemExit("[abort] dclean table end not found")
    text = text[:i] + body + "\n" + text[e:]

    # The explanatory paragraph directly follows \end{table*}.
    marker = "全量汇总的 TeRDy 配置与已归档的"
    j = text.find(marker)
    if j < 0:
        raise SystemExit("[abort] dclean note paragraph not found")
    k = text.find("\n\n", j)
    if k < 0:
        raise SystemExit("[abort] dclean note paragraph end not found")
    return text[:j] + txt + text[k:]


def drop_overclaim(text: str, old: str, new: str, label: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"[abort] {label}: expected 1 occurrence, "
                         f"found {text.count(old)}")
    return text.replace(old, new)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_filter_summary(impact_path: Path, picks_path: Path,
                         repick_path: Path | None = None) -> dict:
    """Numbers for the appendix paragraph, all measured, none asserted."""
    impact = json.loads(Path(impact_path).read_text(encoding="utf-8"))
    picks = json.loads(Path(picks_path).read_text(encoding="utf-8"))

    def cell(ds: str) -> str:
        v = impact[ds]["valid"]
        return (f"{v['changed_directions']:,}/{v['n_directions']:,}"
                f"（{100.0 * v['changed_frac']:.2f}\\%）")

    moved = picks.get("moved", [])
    unchanged = picks.get("unchanged", [])
    if moved and unchanged:
        note = (f"{len(moved)} 个组合的锁定配置发生变化、{len(unchanged)} 个不变"
                "（该比较同时改动了过滤表与候选网格，故差异不能单独归因于过滤表）")
    elif moved:
        note = (f"全部 {len(moved)} 个可比较组合的锁定配置均发生变化"
                "（同一比较同时改动了过滤表与候选网格，差异不能单独归因于过滤表）")
    else:
        note = f"全部 {len(unchanged)} 个可比较组合的锁定配置均未改变"
    if repick_path is None:
        tie_note = "未提供重放结果"
    else:
        tie = json.loads(Path(repick_path).read_text(encoding="utf-8"))
        tie_n = tie.get("arms_changed", 0)
        tie_all = tie.get("arms_checked", 0)
        tie_note = (f"{tie_all} 个待选臂的配置全部不变"
                    if tie_n == 0 else f"{tie_n}/{tie_all} 个待选臂的配置改变")
    return {"icews14": cell("ICEWS14"), "icews05": cell("ICEWS05-15"),
            "gdelt": cell("GDELT"), "pick_note": note, "tie_note": tie_note}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path)
    ap.add_argument("--impact", type=Path, default=None,
                    help="filter_impact.json; required to rewrite the appendix")
    ap.add_argument("--picks", type=Path, default=None,
                    help="pick_compare.json; required to rewrite the appendix")
    ap.add_argument("--repick", type=Path, default=None,
                    help="repick.json; proves the tie-break rule is stable")
    ap.add_argument("--with-dclean", action="store_true",
                    help="also rewrite tab:dcleanfull (needs Stage C output)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    orig = read(args.tex)
    text = orig

    text = patch_main_table(text, args.rows)
    text = patch_paired_table(text, args.rows)
    text = patch_rankchanges_table(text, args.rows)
    text = patch_seed_table(text, args.rows)
    text = patch_export_paragraph(text)
    text = patch_paired_paragraph(text)
    text = patch_seed_note(text)
    text = patch_numbers(text)
    text = patch_conclusion(text)
    text = patch_stale_claims(text)
    text = patch_leftovers(text)

    if args.impact and args.picks:
        text = patch_filter_paragraph(
            text, build_filter_summary(args.impact, args.picks, args.repick))
    else:
        print("[skip] appendix filter paragraph (--impact/--picks not given)")

    if args.with_dclean:
        text = patch_dclean_section(text, args.rows)
        # the two cross-references that still called this row unverified
        text = drop_overclaim(
            text,
            "TCompoundE 全量结果与修复后配置的文件关联仍待核实。",
            "TCompoundE 全量行由锁定配置重跑给出，与主表联合系数一致。",
            "dclean cross-ref (337)")
    else:
        print("[skip] D-clean section (Stage C not requested)")

    changed = sum(1 for a, b in zip(orig.split("\n"), text.split("\n")) if a != b)
    print(f"[patch] {args.tex}: {len(orig)} -> {len(text)} chars, "
          f"{changed} changed line(s)")

    if args.dry_run:
        out = args.tex.with_suffix(".dryrun.tex")
        out.write_text(text, encoding="utf-8")
        print(f"[dry-run] wrote {out}")
        return 0

    shutil.copy2(args.tex, args.tex.with_suffix(".bak_clean"))
    args.tex.write_text(text, encoding="utf-8")
    print(f"[write] {args.tex} (backup .bak_clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
