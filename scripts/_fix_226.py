"""Correct the first leftover anchor (it was written against a post-drop wording)."""
import pathlib

P = pathlib.Path(__file__).resolve().parent / "patch_paper.py"
s = P.read_text(encoding="utf-8")

WRONG = "'TCompoundE 的 D-clean 全量记录虽在汇总稿中存在，该行已由锁定配置在同一切分上重跑，与主表联合系数一致。'"
RIGHT = ("'TCompoundE 的 D-clean 全量记录虽在汇总稿中存在，"
         "但当前本地完成产物与修复后启动配置不一致，故其配置关联仍单独标注未核实。'")
assert s.count(WRONG) == 1, s.count(WRONG)
s = s.replace(WRONG, RIGHT)

DROP_OLD = (
    "        text = drop_overclaim(\n"
    "            text,\n"
    "            \"但当前本地完成产物与修复后启动配置不一致，故其配置关联仍单独标注未核实。\",\n"
    "            \"该行已由锁定配置在同一切分上重跑，与主表联合系数一致。\",\n"
    "            \"dclean cross-ref (226)\")\n"
)
assert s.count(DROP_OLD) == 1, s.count(DROP_OLD)
s = s.replace(DROP_OLD, "")

P.write_text(s, encoding="utf-8")
print("[ok] anchor corrected; bytes", len(s.encode("utf-8")))
