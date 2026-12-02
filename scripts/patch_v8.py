"""Build v8 = v7 + the remaining 20261114-review items (v5 lineage).

Run:  python scripts/patch_v8.py [--dry-run]

Reads   work/v8_numbers.json        (scripts/agg_v8.py output)
        main_v7.tex                 (v5_src tree)
Writes  main_v8.tex                 (same tree, plus a build copy elsewhere)

Every anchor must be unique; the script aborts otherwise. Never edits in place.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import patch_v8_tables as T

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5"
NUM = ROOT / "work" / "v8_numbers.json"


def add_equation_labels(text: str) -> str:
    """v5 labels only eq:fusion; add eq:rank / eq:cp / eq:key."""
    text = T.patch(
        text,
        "\\mathbb I[F_q(o)>F_q(o^+)],\n\\end{equation}",
        "\\mathbb I[F_q(o)>F_q(o^+)],\n\\label{eq:rank}\n\\end{equation}",
        where="replace",
    )
    text = T.patch(
        text,
        "\\mathbf1[o'=o],\n\\end{equation}",
        "\\mathbf1[o'=o],\n\\label{eq:cp}\n\\end{equation}",
        where="replace",
    )
    text = T.patch(
        text,
        "\\qquad v_i=o_i,\n\\end{equation}",
        "\\qquad v_i=o_i,\n\\label{eq:key}\n\\end{equation}",
        where="replace",
    )
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=SRC / "main_v8.tex")
    args = ap.parse_args()

    nums = json.loads(NUM.read_text(encoding="utf-8"))
    text = (SRC / "main_v7.tex").read_text(encoding="utf-8")
    before = len(text)
    steps: list[str] = []

    # ---- 0. equation labels -------------------------------------------------
    text = add_equation_labels(text)
    steps.append("added eq:rank / eq:cp / eq:key labels")

    # ---- 1. tie sensitivity (§4.3, after the ranking-tie paragraph) ---------
    text = T.patch(
        text,
        "本文不作这种等价假设。上述规则只定义最终实体排名；"
        "检索 top-$K$ 在相似度边界上的并列属于另一实现约定，单独列于附录~\\ref{sec:definitions}。",
        T.PROSE_TIE + "\n\n" + T.tab_tie(),
    )
    steps.append("tie sensitivity paragraph + tab:tie inserted")

    # ---- 2. probability-interpolation comparison (§4.3) ---------------------
    text = T.patch(
        text,
        "本文的五臂比较采用同一残差形式；概率插值不参与该比较，两种形式的系数与结果不合并。",
        "本文的五臂比较采用同一残差形式；概率插值作为独立对照单独报告（表~\\ref{tab:interp}），"
        "两种形式的系数与结果不合并，也不跨批次比较优劣，详见下文。",
        where="replace",
    )
    text = T.patch(
        text,
        "两种形式的系数与结果不合并，也不跨批次比较优劣，详见下文。",
        T.PROSE_INTERP + "\n\n" + T.tab_interp(),
    )
    steps.append("probability-interpolation paragraph + tab:interp inserted")

    # ---- 3. final-config Hits (§5.3) ---------------------------------------
    text = T.patch(
        text,
        "逐种子明细见表~\\ref{tab:icewsseeds} 与表~\\ref{tab:seedarms}。"
        "这些结果支持增益方向的一致性，不表示各组合具有相同效应大小。",
        T.PROSE_HK + "\n\n" + T.tab_hkfull(),
    )
    steps.append("final-config Hits paragraph + tab:hkfull inserted")

    # ---- 4. second-backbone capacity upgrade (§5.6) -------------------------
    text = T.patch(
        text,
        "GDELT 的多种子与全量记录在前一节报告，不与公开划分的 DR 三种子均值混合。",
        "\n\n" + T.PROSE_P1,
    )
    steps.append("rank-4000 second backbone paragraph inserted")

    # ---- 5. cost section: new prose + tab:timing ---------------------------
    old_cost = (
        "在 GDELT D-clean 全量 504,718 个测试方向上，TeRDy 的建库、查询投影与骨干打分合计约 1,956 秒，"
        "TCompoundE 约 927 秒；五臂评测时间分别为 157 与 146 秒，纯检索单跑均约 41 秒，打乱单跑约 65 与 64 秒。"
        "缓存体积约 966 与 962 MiB，报告峰值显存约 24 GB。上述阶段包含不同操作，尚不能据其比例计算独立的骨干推理倍数。"
    )
    text = T.patch(text, old_cost, T.COST_NEW, where="replace")
    steps.append("cost paragraph rewritten + tab:timing inserted")

    # ---- 6. D-clean full-scale five arms -----------------------------------
    text = T.replace_float(text, "tab:dcleanfull", T.tab_dcleanfull(nums))
    text = T.patch(
        text,
        "TeRDy 使用 $K=256,\\tau=0.1,\\gamma_{CP}=5,\\gamma_{DR}=10$；"
        "TCompoundE 使用 $K=128,\\tau=0.1,\\gamma_{CP}=20,\\gamma_{DR}=80$，均与子样本主表锁定配置相同。"
        "全量比较在此仅报告点估计，不借用子样本区间。",
        "两种骨干的各臂均在干净 VALID-1 上独立选参：CP 与 DR 各扫 8 档强度、3 组近邻配置，"
        "纯检索按同样 3 组近邻配置选点。TeRDy 独立选中的双源配置与子样本锁定值相同"
        "（$K=256,\\tau=0.1,\\gamma_{CP}=5,\\gamma_{DR}=10$），构成一次交叉验证；"
        "TCompoundE 的独立最优点为 $K=128,\\tau=0.1,\\gamma_{CP}=5,\\gamma_{DR}=40$，"
        "与子样本锁定值 $(\\gamma_{CP}=20,\\gamma_{DR}=80)$ 不同，两种配置的全量双源分别为 0.410580 与 0.412990。"
        "全量比较在此仅报告点估计，不借用子样本区间。",
        where="replace",
    )
    steps.append("tab:dcleanfull replaced with the independent-selection full run")

    # ---- 7. paired intervals + rank changes (three seeds) ------------------
    text = T.replace_float(text, "tab:alignedci", T.tab_alignedci(nums) + T.PROSE_ISOLATION + "\n\n" + T.tab_isolation())
    text = T.patch(
        text,
        "\\paragraph{双源相对最佳单源。}六组合 seed0 的双源点估计均高于验证集选定的最佳单源："
        "ICEWS 四组合的参照为 DR，GDELT 两组合为纯检索。"
        "ICEWS14/TeRDy 的增量为 0.000765，名义 95\\% 配对区间为 $[-0.000005,+0.001505]$，包含零；"
        "ICEWS05-15/TeRDy 为 0.001673，区间为 $[+0.001052,+0.002282]$。"
        "六个 seed0 比较中，五个名义 95\\% 配对区间为正，ICEWS14/TeRDy 的区间跨零。"
        "不同组合的效应大小及不确定性明显不同，不能据此归纳普遍互补规律。",
        "\\paragraph{双源相对最佳单源。}六组合、三种子共 18 个双源点估计全部高于该 seed 在验证集选定的最佳单源："
        "ICEWS 四组合的参照为 DR，GDELT 两组合为纯检索。按 seed 分别作事实级配对 bootstrap 后，"
        "18 个名义 95\\% 区间中有 16 个不含零；跨零的两个都属于 ICEWS14/TeRDy（seed1 为 "
        "$[-0.000524,+0.000636]$，seed2 为 $[-0.001039,+0.001178]$），"
        "该组合三种子的平均增益也只有 $+0.000289\\pm0.000412$。"
        "因此除 ICEWS14/TeRDy 外，其余五个组合的增益在三种子上方向一致且区间不含零；"
        "不同组合的效应大小差异明显（从 $+0.0016$ 到 $+0.0090$），不能据此归纳普遍互补规律。",
        where="replace",
    )
    steps.append("paired-interval paragraph rewritten for three seeds")
    steps.append("tab:alignedci -> three seeds, isolation paragraph appended")
    text = T.replace_float(text, "tab:rankchanges", T.tab_rankchanges(nums) + T.PROSE_MECH)
    steps.append("tab:rankchanges -> three seeds, mechanism paragraph appended")

    # ---- 8. seen/unseen table (three seeds) --------------------------------
    text = T.replace_float(text, "tab:seen", T.tab_seen(nums))
    steps.append("tab:seen -> three seeds")

    # ---- 8b. frequency-variant ablation (three seeds) ----------------------
    freq_path = ROOT / "work" / "v8_freq.json"
    if freq_path.exists():
        freq = json.loads(freq_path.read_text(encoding="utf-8"))
        text = T.replace_float(text, "tab:freq", T.tab_freq(freq))
        steps.append("tab:freq -> three seeds")
    else:
        steps.append("tab:freq skipped (work/v8_freq.json missing)")

    # ---- 8c. bucket tables (coverage + agreement) to three seeds ----------
    cov_path = ROOT / "work" / "v8_coverage.json"
    agr_path = ROOT / "work" / "v8_agreement.json"
    if cov_path.exists():
        cov = json.loads(cov_path.read_text(encoding="utf-8"))
        text = T.replace_float(text, "tab:coverage", T.tab_coverage(cov))
        steps.append("tab:coverage -> three seeds (model-free rebuild)")
    else:
        steps.append("tab:coverage skipped (work/v8_coverage.json missing)")
    if agr_path.exists():
        agr = json.loads(agr_path.read_text(encoding="utf-8"))
        cov = json.loads(cov_path.read_text(encoding="utf-8")) if cov_path.exists() else {}
        text = T.replace_float(text, "tab:agreement", T.tab_agreement(agr, cov))
        steps.append("tab:agreement -> three seeds (local+3090 neighbour caches)")
    else:
        steps.append("tab:agreement skipped (work/v8_agreement.json missing)")

    # ---- 8d. the two bucket paragraphs: seed0 batch -> three-seed final config
    text = T.patch(
        text,
        "\\paragraph{CP 覆盖。}按训练先验中具有正支持的候选对象数 $h_q$ 划分为 0、1--9 与至少 10；"
        "该计数不等于历史事件条数。表~\\ref{tab:coverage} 显示，ICEWS05-15/TeRDy 的低覆盖组中双源弱于 DR，"
        "高覆盖组则有正增量。GDELT 全部查询进入高覆盖组，覆盖分桶在该数据集上没有区分力。"
        "历史覆盖与增益并非在所有组合中单调对应。",
        "\\paragraph{CP 覆盖。}按训练先验中具有正支持的候选对象数 $h_q$ 划分为 0、1--9 与至少 10；"
        "该计数只读 TRAIN 与查询，与模型无关，因此三种子的分桶成员完全相同（表~\\ref{tab:coverage}）。"
        "各臂按每个种子自己在 VALID-1 上选定的最终配置计算，不再借用诊断批次。"
        "ICEWS05-15/TeRDy 的低覆盖组中双源弱于 DR，且三个种子分别为 $-0.0042$、$-0.0026$、$-0.0021$，是六个组合中唯一三种子同号且为负的桶；"
        "该组合的高覆盖组则有正增量。ICEWS14/TeRDy 的三个桶增益都在 $0.001$ 以下，"
        "其中低覆盖组三 seed 不同号。GDELT 全部查询进入高覆盖组，覆盖分桶在该数据集上没有区分力。"
        "历史覆盖与增益并非在所有组合中单调对应。",
        where="replace",
    )
    text = T.patch(
        text,
        "\\paragraph{CP--DR 一致性。}一致性诊断比较 CP 先验首选与最近 DR 邻居的客体，不是聚合 DR 分布的 argmax。"
        "表~\\ref{tab:agreement} 因而是两通道一致性的代理诊断，分桶不使用 TEST 正确答案。",
        "\\paragraph{CP--DR 一致性。}一致性诊断比较 CP 先验首选与最近 DR 邻居的客体，不是聚合 DR 分布的 argmax；"
        "前者是 CP 先验的 argmax，后者是每个种子自己的邻居缓存中的 top-1，两者都不读取 TEST 正确答案。"
        "表~\\ref{tab:agreement} 因而只是两通道一致性的代理诊断。",
        where="replace",
    )
    steps.append("bucket paragraphs rewritten for three seeds")

    # ---- 8e. limitation paragraphs: the "GDELT 全量结果仅为 seed0" clause is
    # stale since rev4 (the D-clean full-scale table is three seeds and the two
    # bucket tables are now full-scale three seeds as well).
    text = T.patch(
        text,
        "\u4e09\u79cd\u5b50\u65b9\u5411\u4e00\u81f4\u4e0d\u7b49\u4e8e\u6548\u5e94\u91cf\u7a33\u5b9a\uff1b"
        "GDELT \u5168\u91cf\u7ed3\u679c\u4ec5\u4e3a seed0\uff0c\u8054\u5408\u6700\u4f18\u6027\u53d7\u641c\u7d22\u9884\u7b97\u9650\u5236\uff0c"
        "\u6700\u8fd1\u90bb\u4e00\u81f4\u6027\u4e5f\u4ec5\u662f\u4ee3\u7406\u8bca\u65ad\u3002",
        "\u4e09\u79cd\u5b50\u65b9\u5411\u4e00\u81f4\u4e0d\u7b49\u4e8e\u6548\u5e94\u91cf\u7a33\u5b9a\uff1b"
        "GDELT \u7684 D-clean \u5168\u91cf\u5b9e\u9a8c\u5df2\u5728\u4e09\u4e2a\u79cd\u5b50\u4e0a\u5b8c\u6210\uff0c"
        "\u8986\u76d6\u5206\u6876\u4e0e\u4e00\u81f4\u6027\u5206\u6876\u540c\u6837\u662f\u4e09\u4e2a\u79cd\u5b50\u3001\u5168\u91cf\u65b9\u5411\u7684\u7ed3\u679c\uff1b"
        "\u4f46\u8fd9\u4e24\u7c7b\u5206\u6876\u53ea\u662f\u63cf\u8ff0\u6027\u5206\u89e3\uff0c\u4e0d\u627f\u62c5\u56e0\u679c\u89e3\u91ca\uff0c"
        "\u4e14\u4e00\u81f4\u6027\u4ee3\u7406\u4e0d\u7b49\u4e8e\u805a\u5408 DR \u5206\u5e03\u7684\u4e00\u81f4\u6027\uff1b"
        "\u8054\u5408\u6700\u4f18\u6027\u4ecd\u53d7\u641c\u7d22\u9884\u7b97\u9650\u5236\u3002",
        where="replace",
    )
    text = T.patch(
        text,
        "\u6700\u8fd1\u90bb\u5ba2\u4f53\u4e00\u81f4\u6027\u662f\u4ee3\u7406\u8bca\u65ad\uff0c\u4e0d\u80fd\u66ff\u4ee3\u805a\u5408 DR \u5206\u5e03\u7684\u4e00\u81f4\u6027\uff0c"
        "\u4e5f\u4e0d\u80fd\u636e\u8986\u76d6\u6876\u5747\u503c\u5efa\u7acb\u673a\u5236\u56e0\u679c\u89e3\u91ca\u3002"
        "GDELT \u5168\u91cf\u7ed3\u679c\u4ec5\u4e3a seed0\uff0c\u4e0d\u80fd\u7b49\u540c\u4e8e\u591a\u79cd\u5b50\u5168\u91cf\u7a33\u5b9a\u6027\u3002",
        "\u6700\u8fd1\u90bb\u5ba2\u4f53\u4e00\u81f4\u6027\u662f\u4ee3\u7406\u8bca\u65ad\uff0c\u4e0d\u80fd\u66ff\u4ee3\u805a\u5408 DR \u5206\u5e03\u7684\u4e00\u81f4\u6027\uff0c"
        "\u4e5f\u4e0d\u80fd\u636e\u8986\u76d6\u6876\u5747\u503c\u5efa\u7acb\u673a\u5236\u56e0\u679c\u89e3\u91ca\u3002"
        "GDELT \u7684 D-clean \u5168\u91cf\u5b9e\u9a8c\u4e0e\u4e24\u5f20\u5206\u6876\u8868\u5747\u4e3a\u4e09\u4e2a\u79cd\u5b50\u3001\u5168\u91cf\u65b9\u5411\u7684\u7ed3\u679c\uff0c"
        "\u4f46\u4e00\u81f4\u6027\u4ee3\u7406\u4ecd\u4e0d\u7b49\u4e8e\u805a\u5408 DR \u5206\u5e03\u7684\u4e00\u81f4\u6027\u3002",
        where="replace",
    )
    steps.append("limitation paragraphs: drop the stale 'GDELT full results are seed0 only' clause")

    # ---- 9. new appendix subsections --------------------------------------
    text = T.patch(
        text,
        "\\section{复现核验与研究限制}",
        T.PROSE_KERNEL + T.PROSE_GDELTPUB + "\n\n",
        where="before",
    )
    steps.append("appendix: CP kernel sweep + public-GDELT dual-source subsections inserted")

    out = args.out
    for s in steps:
        print(f"[step] {s}")
    print(f"[size] {before} -> {len(text)} chars ({len(text) - before:+d})")
    if args.dry_run:
        print("[dry-run] nothing written")
        return
    out.write_text(text, encoding="utf-8")
    print(f"[out] {out}")


if __name__ == "__main__":
    main()