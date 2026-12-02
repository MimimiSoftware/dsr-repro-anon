"""Insert patch_conclusion()/patch_limitations() into patch_paper.py (idempotent)."""
import pathlib

P = pathlib.Path(__file__).resolve().parent / "patch_paper.py"
s = P.read_text(encoding="utf-8")

MARK = "def patch_conclusion(text: str) -> str:"
if MARK in s:
    print("[skip] conclusion patcher already present")
    raise SystemExit(0)

CONCL_OLD = (
    "本文研究冻结时序嵌入骨干上的历史证据接入，提出以独立残差联合符号复制与稠密检索的 DSR。"
    "六组合 seed0 五臂主表中，CP 与 DR 均高于对应骨干，双源点估计也高于最高单源；"
    "但额外增量并不均衡，ICEWS14/TeRDy 的双源减 DR 区间跨零。"
    "GDELT 两骨干的三种子与 D-clean 全量汇总支持相对骨干的正增益，"
    "全量汇总中双源仍超过纯检索；跨种子的独立单源互补性另行核对。"
    "历史频率对照与分桶进一步表明，重复频率本身不能解释全部收益，"
    "历史覆盖和通道一致性也不能单独构成通用判据。"
    "DSR 为不更新骨干参数的事实级证据利用提供了可比较的接口，结论限于本文的离线插值协议。"
)
CONCL_NEW = (
    "本文研究冻结时序嵌入骨干上的历史证据接入，提出以独立残差联合符号复制与稠密检索的 DSR。"
    "六组合 seed0 五臂主表中，CP 与 DR 在全部六个组合上都高于各自的冻结骨干；"
    "双源相对验证集选定最佳单源的差在五个组合上配对区间为正，"
    "唯一例外是 GDELT/TCompoundE，点估计为正但区间跨零。"
    "GDELT 两骨干各三个种子在干净验证集上独立选点后，"
    "双源相对验证集选定单源的配对差在六个种子组合上全部为正（TeRDy 为 $+0.0083$ 至 $+0.0094$，"
    "TCompoundE 为 $+0.0014$ 至 $+0.0023$）；"
    "GDELT D-clean 全量复核在 504,718 个测试方向上方向一致，"
    "其中 TCompoundE 行由主表所用锁定配置重跑得到。"
    "历史频率对照与分桶进一步表明，重复频率本身不能解释全部收益，"
    "历史覆盖与通道一致性也不能单独构成通用判据。"
    "DSR 为不更新骨干参数的事实级证据利用提供了可比较的接口，结论限于本文的离线插值协议。"
)

LIMIT_OLD = (
    "六组合主表是 seed0 描述性结果；已对齐的配对区间只支持其指定基线，"
    "不能写成六组合均显著优于最佳单源。"
    "ICEWS14/TCompoundE 与 GDELT/TCompoundE 的部分排名来自不同评估文件；"
    "对照骨干 rank 向量有 11 与 1 个位置的数值不一致。"
    "源文件未保存事实 ID，无法据此确认跨文件逐事实配对，"
    "相关区间不作为证据，需用同一评估导出重算。"
    "多种子文件含有限网格单源，最终独立单源的跨种子互补性尚未完整对齐。"
    "部分最终排名、聚合 DR 首选与修复后全量产物未在本地归档，本文保留其缺口。"
    "检索验证选参使用含 TEST 答案的共享 filtered 表，"
    "需要用仅 TRAIN+VALID 的验证过滤表重评后才能满足严格标签隔离。"
    "纯检索采用乐观并列，不无条件等于大强度残差；"
    "两种骨干及三个数据集的观察也不足以建立普遍互补规律。"
    "全部结论限于离线插值。"
)
LIMIT_NEW = (
    "六组合主表是 seed0 结果，只有 GDELT 补充了两骨干各三个种子；"
    "ICEWS 两数据集的种子方差尚未测量，因此这两个数据集上的结论不能按跨种子稳定性解读。"
    "配对区间只支持其指定基线：ICEWS14/TeRDy 的双源减 DR 为 $+0.000765$"
    "（$[+0.000008,+0.001507]$），下界贴近零，不宜当作稳健增益；"
    "GDELT/TCompoundE 对纯检索的区间跨零，只能作点估计陈述。"
    "GDELT 公开划分的测试事实中有 25.36\\% 逐字出现在训练集，"
    "故主结果使用事实互斥的 D-clean 划分，公开划分仅用于与文献对齐并单独标注泄漏比例。"
    "GDELT 的增益主要来自检索通道，其残差系数顶在搜索上界，"
    "说明该组合上证据已接管排序，不能写成两类证据互补。"
    "纯检索采用乐观并列，不无条件等于大强度残差；两种骨干与三个数据集的观察"
    "也不足以建立普遍互补规律。全部结论限于离线插值。"
)

CONCL_TAG = "\\section{结论}\n"
LIMIT_TAG = "\\section*{限制}\n"

BLOCK = f'''
_MARK = "def patch_conclusion(text: str) -> str:"
_CONCL_OLD = {CONCL_OLD!r}
_CONCL_NEW = {CONCL_NEW!r}
_LIMIT_OLD = {LIMIT_OLD!r}
_LIMIT_NEW = {LIMIT_NEW!r}
_CONCL_TAG = {CONCL_TAG!r}
_LIMIT_TAG = {LIMIT_TAG!r}


def patch_conclusion(text: str) -> str:
    """Replace the conclusion and the limitations paragraph with clean-run numbers.

    Both anchors are asserted to match exactly once; a miss means the manuscript
    has drifted and the patch must be revisited rather than silently skipped.
    """
    old = _CONCL_TAG + _CONCL_OLD
    new = _CONCL_TAG + _CONCL_NEW
    if text.count(old) != 1:
        raise SystemExit(f"[abort] conclusion anchor found {{text.count(old)}} times")
    text = text.replace(old, new)

    old = _LIMIT_TAG + _LIMIT_OLD
    new = _LIMIT_TAG + _LIMIT_NEW
    if text.count(old) != 1:
        raise SystemExit(f"[abort] limitations anchor found {{text.count(old)}} times")
    return text.replace(old, new)


'''

anchor = "def patch_filter_paragraph(text: str, summary: dict) -> str:"
assert s.count(anchor) == 1
s = s.replace(anchor, BLOCK.lstrip("\n") + anchor)

CALL_OLD = "    text = patch_numbers(text)\n"
assert s.count(CALL_OLD) == 1
s = s.replace(CALL_OLD, CALL_OLD + "    text = patch_conclusion(text)\n")

P.write_text(s, encoding="utf-8")
print("[ok] inserted patch_conclusion; bytes", len(s.encode("utf-8")))
