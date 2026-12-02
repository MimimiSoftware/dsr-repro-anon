"""Fix the three leftover sentences the earlier passes garbled or left stale."""
import pathlib

P = pathlib.Path(__file__).resolve().parent / "patch_paper.py"
s = P.read_text(encoding="utf-8")

MARK = "def patch_leftovers(text: str) -> str:"
if MARK in s:
    print("[skip] patch_leftovers already present")
    raise SystemExit(0)

REPL = [
    # 226 -- the D-clean sentence lost its connective and now reads as a fragment
    ("TCompoundE 的 D-clean 全量记录虽在汇总稿中存在，"
     "该行已由锁定配置在同一切分上重跑，与主表联合系数一致。",
     "TCompoundE 的 D-clean 全量行由主表所用锁定配置在同一切分上重跑得到，"
     "与主表的联合系数一致，见表~\\ref{tab:dcleanfull}。"),
    # 588 -- the reproduction package now ships the checkpoints and caches
    ("六组合最终各臂源文件、匹配均值、比较的样本规模及过滤表 SHA-256 已随统计 JSON 归档。"
     "本地复现包未包含全部最终缓存与检查点权重，缺失项目不能仅凭均值恢复。",
     "六组合各臂的源文件、配对均值、样本规模与过滤表 SHA-256 随统计 JSON 一并归档；"
     "复现包同时发布四个数据划分、主表所需的十一个冻结检查点、全部排名导出与逐查询统计，"
     "并附一键校验脚本，可按事实编号重算本文全部表格。"),
    # 590 -- this paragraph still claims the leak is unfixed
    ("filtered ranking 的键与并列规则、训练验证和检索验证所用过滤表的区别见本附录末。"
     "图谱事实互斥不自动保证过滤标签隔离，也不等价于时间外推。"
     "当前检索选参读取含 TEST 答案的共享过滤表，这一实际设置在正文限制中说明。",
     "filtered ranking 的键与并列规则、训练验证和检索验证所用过滤表的区别见本附录末。"
     "图谱事实互斥不自动保证过滤标签隔离，也不等价于时间外推。"
     "训练期的停止准则自始使用仅由 TRAIN 与 VALID 构造的验证过滤表；"
     "检索阶段的验证选参早期复用了含 TEST 答案的共享过滤表，"
     "该问题已按划分改为分别读取干净过滤表并重跑，"
     "受影响比例、重选结果与并列规则见本附录末段。"),
]

BLOCK = f'''
_LEFTOVER_REPL = {REPL!r}


def patch_leftovers(text: str) -> str:
    """Fix sentences that earlier passes garbled or left stale."""
    for old, new in _LEFTOVER_REPL:
        if text.count(old) != 1:
            raise SystemExit(
                f"[abort] leftover anchor found {{text.count(old)}} times: {{old[:60]}}")
        text = text.replace(old, new)
    return text


'''

anchor = "def patch_filter_paragraph(text: str, summary: dict) -> str:"
assert s.count(anchor) == 1
s = s.replace(anchor, BLOCK.lstrip("\n") + anchor)

CALL_OLD = "    text = patch_stale_claims(text)\n"
assert s.count(CALL_OLD) == 1
s = s.replace(CALL_OLD, CALL_OLD + "    text = patch_leftovers(text)\n")

P.write_text(s, encoding="utf-8")
print("[ok] inserted patch_leftovers; bytes", len(s.encode("utf-8")))
