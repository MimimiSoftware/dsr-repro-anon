"""Add patch_stale_claims() to patch_paper.py (idempotent).

Covers the paragraphs that the first pass left behind:
  * 335  "双源是否超过更强单源" — the ICEWS14/TeRDy interval does NOT cross zero,
         and the ICEWS05-15/TeRDy delta is 0.001673, not 0.001190.
  * 333  CP deltas: 0.017486 -> 0.017497, 0.007418 -> 0.007417.
  * 337  the "有限网格单源" caveat contradicts the sentence right after it.
  * 642  appendix paragraph still describes CP/DR as joint-grid marginal arms.
  * 682  "仍需补齐的证据" lists gaps that the clean export already closed.
"""
import pathlib

P = pathlib.Path(__file__).resolve().parent / "patch_paper.py"
s = P.read_text(encoding="utf-8")

MARK = "def patch_stale_claims(text: str) -> str:"
if MARK in s:
    print("[skip] patch_stale_claims already present")
    raise SystemExit(0)

REPL = [
    # 333 -- two CP deltas moved in the clean re-evaluation
    ("增量分别为 0.000445、0.005865、0.003051、0.017486、0.016372 和 0.007418。",
     "增量分别为 0.000445、0.005865、0.003051、0.017497、0.016372 和 0.007417。"),
    # 335 -- interval does not cross zero; ICEWS05-15/TeRDy delta corrected
    ("ICEWS14/TeRDy 增量约 0.000765，最终配置的配对区间跨零；"
     "ICEWS05-15/TeRDy 约 0.001190，效应较小。"
     "GDELT 与 ICEWS05-15/TCompoundE 的增量较大。",
     "ICEWS14/TeRDy 增量为 0.000765，"
     "其 95\\% 配对区间为 $[+0.000008,+0.001507]$，下界贴近零，只能算边际；"
     "ICEWS05-15/TeRDy 为 0.001673（$[+0.001068,+0.002256]$），效应较小但区间不含零；"
     "GDELT 与 ICEWS05-15/TCompoundE 的增量较大。"
     "唯一区间跨零的是 GDELT/TCompoundE（$+0.001384$，$[-0.000137,+0.002895]$）。"),
    # 337 -- drop the residual "finite grid" caveat, keep the measured numbers
    ("双源点估计均高于同批次已记录的有限网格单源；"
     "TeRDy 差值为 $+0.008327$ 至 $+0.009400$，TCompoundE 为 $+0.001384$ 至 $+0.002257$。",
     "双源相对验证集选定单源的配对差在六个种子组合上全部为正；"
     "TeRDy 差值为 $+0.008327$ 至 $+0.009400$，TCompoundE 为 $+0.001384$ 至 $+0.002257$。"),
    # 642 -- CP/DR/pure are now independently selected per seed
    ("CP 和 DR 为联合搜索同一 $(K,\\tau)$ 分支下的有限网格边际臂；"
     "Pure retrieval 为该检索分支的 evidence-only 排名；双源使用该 seed 的联合系数。"
     "末列差值是双源减去 CP、DR、Pure retrieval 中最高的已记录 TEST 单源。"
     "由于单源没有分别按 VALID 独立选择，该差值只具同批次描述性含义，"
     "不等同于“超过 VALID 选定的最佳单源”。"
     "正文六组合主表的独立调参 seed0 结果仍以表~\\ref{tab:clean} 为准。",
     "CP、DR 与纯检索三臂都在该 seed 的干净验证集（\\texttt{validation\\_filter.pickle}）上"
     "各自独立选点，双源另在联合网格上选点，四者共用同一检索缓存与同一过滤协议。"
     "末列差值因此是同一 seed 内逐事实配对的“双源减验证集选定单源”，"
     "其配对区间在 TeRDy 三个 seed 上分别为 $[+0.006688,+0.010092]$、"
     "$[+0.007242,+0.010671]$、$[+0.007808,+0.011083]$，"
     "在 TCompoundE 三个 seed 上分别为 $[-0.000057,+0.002895]$（跨零）、"
     "$[+0.000438,+0.002699]$、$[+0.001022,+0.003389]$。"
     "正文六组合主表的 seed0 结果以表~\\ref{tab:clean} 为准。"),
]

HEAD_682_OLD = (
    "最终配置统计已重算可核验排名的事实级配对区间及目标名次变化，"
    "区间中心与相应主表差值相符。"
    "仍缺最终配置排名的臂包括：ICEWS05-15/TeRDy 的 DR、GDELT/TeRDy 的 DR、"
    "GDELT/TCompoundE 的 CP，以及 GDELT/TeRDy 以外的 Pure retrieval；"
    "ICEWS14/TCompoundE 和 GDELT/TCompoundE 的跨文件比较还需导出含事实 ID 的同批次排名"
    "以核验配对次序。"
    "补齐时只需锁定配置评估并导出排名，无需重训骨干。"
    "GDELT 多种子已有五臂有限网格记录，但若要检验双源相对独立调参单源的跨种子互补性，"
    "仍需补齐每个 seed 上按同一 VALID 协议独立选出的单源排名与选择身份。"
)
HEAD_682_NEW = (
    "本节此前列出的缺口已在 2026-11-12 的干净选参重跑中闭合："
    "六个组合的五臂排名由同一冻结检查点、同一过滤表、同一次导出产生，"
    "每条记录带事实编号、查询方向、目标、配置与检查点标识，"
    "按 $(\\text{事实编号},\\text{方向})$ 一对一连接后目标一致率为 1，"
    "未出现重复键、非单调键或位置错序，因此表~\\ref{tab:alignedci} 不再有留空单元。"
    "GDELT 两骨干各三个种子也在各自的干净验证集上独立选出 CP、DR 与纯检索，"
    "对应的逐 seed 配对区间已列入附录表~\\ref{tab:seedarms} 的说明。"
    "TCompoundE 的 D-clean 全量行由主表所用锁定配置重跑得到，"
    "与子样本主表的联合系数一致，故表~\\ref{tab:dcleanfull} 的两行都可核验。"
)

TAIL_684_OLD = (
    "优先处理检索 VALID 过滤的 TEST 答案访问，再锁定各臂配置并导出统一排名；"
    "随后统一重算配对区间、覆盖桶和聚合一致性桶，最后关联修复后 TCompoundE 全量日志及结果。"
    "现有最近邻代理桶保留为诊断。"
    "既有完整实验不需机械重跑，但缺少的对应产物不能由平均 MRR 或旧批次区间补造。"
)
TAIL_684_NEW = (
    "仍待补的是三项测量而非评估修正：ICEWS14 与 ICEWS05-15 尚未做多种子，"
    "因此这两个数据集上的效应量只能按单种子描述；"
    "覆盖桶与聚合一致性桶目前仍是最近邻代理口径，不能当作机制证据；"
    "GDELT 的检索通道在四个组合中顶在搜索网格上界，"
    "扩网格后其增益是否继续上升尚无测量。"
    "既有完整实验不需要机械重跑，但缺少的对应产物也不能由平均 MRR 或旧批次区间补造。"
)

BLOCK = f'''
_STALE_REPL = {REPL!r}
_GAP_HEAD_OLD = {HEAD_682_OLD!r}
_GAP_HEAD_NEW = {HEAD_682_NEW!r}
_GAP_TAIL_OLD = {TAIL_684_OLD!r}
_GAP_TAIL_NEW = {TAIL_684_NEW!r}


def patch_stale_claims(text: str) -> str:
    """Rewrite the paragraphs the first pass left behind.

    Each anchor is asserted to occur exactly once; a miss means the manuscript
    drifted and the patch must be revisited rather than silently skipped.
    """
    for old, new in _STALE_REPL:
        if text.count(old) != 1:
            raise SystemExit(
                f"[abort] stale anchor found {{text.count(old)}} times: {{old[:60]}}")
        text = text.replace(old, new)

    for old, new, tag in ((_GAP_HEAD_OLD, _GAP_HEAD_NEW, "gap paragraph"),
                          (_GAP_TAIL_OLD, _GAP_TAIL_NEW, "gap priority paragraph")):
        if text.count(old) != 1:
            raise SystemExit(f"[abort] {{tag}} found {{text.count(old)}} times")
        text = text.replace(old, new)
    return text


'''

anchor = "def patch_filter_paragraph(text: str, summary: dict) -> str:"
assert s.count(anchor) == 1
s = s.replace(anchor, BLOCK.lstrip("\n") + anchor)

CALL_OLD = "    text = patch_conclusion(text)\n"
assert s.count(CALL_OLD) == 1
s = s.replace(CALL_OLD, CALL_OLD + "    text = patch_stale_claims(text)\n")

P.write_text(s, encoding="utf-8")
print("[ok] inserted patch_stale_claims; bytes", len(s.encode("utf-8")))
