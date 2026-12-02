"""Emit the before/after comparison (old preset TCompoundE vs paper-config TCompoundE)."""
import json
import statistics as st

L = "results/local/"
NEW = json.load(open(L + "tce_paper/six_rows_summary.json"))
ISOV = json.load(open(L + "tce_paper/iso_valid_summary.json"))
ISOT = json.load(open(L + "tce_paper/iso_test_summary.json"))

# paper Tab.7 (tab:clean), seed0, exact printed values
OLD = {
    "ICEWS14/TeRDy":      dict(n=17926, base=0.6466, cp=0.6470, dr=0.6503, both=0.6511, pure=0.6282, d=0.000765),
    "ICEWS14/TCE":        dict(n=17926, base=0.6282, cp=0.6341, dr=0.6429, both=0.6456, pure=0.6395, d=0.002732),
    "ICEWS05-15/TeRDy":   dict(n=92184, base=0.6979, cp=0.7010, dr=0.7021, both=0.7038, pure=0.6618, d=0.001673),
    "ICEWS05-15/TCE":     dict(n=92184, base=0.6586, cp=0.6761, dr=0.6853, both=0.6944, pure=0.6829, d=0.009030),
    "GDELT/TeRDy":        dict(n=31546, base=0.3276, cp=0.3440, dr=0.3964, both=0.4073, pure=0.3990, d=0.008327),
    "GDELT/TCE":          dict(n=31546, base=0.2168, cp=0.2242, dr=0.3995, both=0.4075, pure=0.4029, d=0.004639),
}
OLD_ISO_TEST = {
    "ICEWS14/TeRDy": 0.000512, "ICEWS14/TCE": 0.002239,
    "ICEWS05-15/TeRDy": 0.001673, "ICEWS05-15/TCE": 0.008966,
    "GDELT/TeRDy": 0.012694, "GDELT/TCE": 0.009822,
}
# new: stride-16 subsample for the two GDELT/TCE cells so n matches
GDELT_TCE_S16 = {0: dict(base=0.283150, cp=0.295466, dr=0.396960, both=0.405347, pure=0.399742),
                 1: dict(base=0.282904, cp=0.294784, dr=0.396915, both=0.405112, pure=0.399752),
                 2: dict(base=0.284498, cp=0.295586, dr=0.397106, both=0.405050, pure=0.400145)}


def new_seed0(v, s16=False):
    if s16:
        r = GDELT_TCE_S16[0]
        d = dict(r)
    else:
        r = NEW[v][0]
        d = dict(base=r["base"], cp=r["cp"], dr=r["dr"], both=r["both"], pure=r["pure"])
    best = max([(d["cp"], "CP"), (d["dr"], "DR"), (d["pure"], "pure"), (d["base"], "骨干")])
    d["best_name"] = best[1]
    d["d"] = d["both"] - best[0]
    return d


NEW_MAP = {
    "ICEWS14/TCE": ("ICEWS14", False, "ICEWS14"),
    "ICEWS05-15/TCE": ("ICEWS05-15", False, "ICEWS05-15"),
    "GDELT/TCE": ("GDELT_DCLEAN", True, "GDELT_DCLEAN"),
}


def f4(x):
    return "%.4f" % x


def fp(x):
    return "%+.6f" % x


rows = []
for k in ["ICEWS14/TCE", "ICEWS05-15/TCE", "GDELT/TCE"]:
    v, s16, iso_key = NEW_MAP[k]
    nd = new_seed0(v, s16)
    o = OLD[k]
    iso_new = ISOT.get(iso_key)
    isov = st.mean([r["jall"] - r["oall"] for r in ISOV[iso_key]])
    rows.append(dict(
        key=k, n=o["n"],
        base_o=o["base"], base_n=nd["base"],
        dsr_o=o["both"], dsr_n=nd["both"],
        d_o=o["d"], d_n=nd["d"],
        best_o="DR" if k.startswith("ICEWS") else "pure",
        best_n=nd["best_name"],
        iso_o=OLD_ISO_TEST[k],
        iso_n_test=iso_new, iso_n_valid=isov,
    ))

lines = []
lines.append("# 换骨干前后对照：旧 preset TCompoundE vs 作者配置 TCompoundE")
lines.append("")
lines.append("口径：两侧都是 seed0、TEST filtered 双向、VALID-1 选点。旧侧数字取自论文表 7（`tab:clean`）"
             "的印刷值；新侧 GDELT 两格用 stride-16 子样本（n=31,546）与旧表同口径。"
             "Δ₂ = 双源 − TEST 上最强的单源；Δ₃ = 同一 K/τ/γ_DR 下把 γ_CP 归零的配对差。")
lines.append("")
lines.append("## 一、三格 TCompoundE 的变化（论文里被换掉的）")
lines.append("")
lines.append("| 组合 | 骨干 | DSR | Δ₂ | Δ₃（配对） | 最佳单源 |")
lines.append("|---|---|---|---|---|---|")
for r in rows:
    lines.append("| %s | %s → **%s** | %s → **%s** | %s → **%s** | %s → **%s** | %s → %s |" % (
        r["key"], f4(r["base_o"]), f4(r["base_n"]),
        f4(r["dsr_o"]), f4(r["dsr_n"]),
        fp(r["d_o"]), fp(r["d_n"]),
        fp(r["iso_o"]), ("%s(TEST)" % fp(r["iso_n_test"])) if r["iso_n_test"] is not None else ("%s(VALID)" % fp(r["iso_n_valid"])),
        r["best_o"], r["best_n"]))

lines.append("")
lines.append("## 二、四格五臂明细（新骨干，3 seed 均值；GDELT 为 stride-16）")
lines.append("")
lines.append("| 变体 | 骨干 | +CP | +DR | DSR | 纯检索 | Δ₂ | Δ₃(V1/V2/ALL) |")
lines.append("|---|---|---|---|---|---|---|---|")
for v in ["ICEWS14", "ICEWS05-15", "GDELT_DCLEAN"]:
    m = {kk: st.mean([r[kk] for r in NEW[v]]) for kk in ("base", "cp", "dr", "both", "pure", "delta")}
    iv = ISOV[v]
    lines.append("| %s | %s | %s | %s | **%s** | %s | **%s** | %s/%s/%s |" % (
        v, f4(m["base"]), f4(m["cp"]), f4(m["dr"]), f4(m["both"]), f4(m["pure"]), fp(m["delta"]),
        fp(st.mean([r["jv1"] - r["ov1"] for r in iv])),
        fp(st.mean([r["jv2"] - r["ov2"] for r in iv])),
        fp(st.mean([r["jall"] - r["oall"] for r in iv]))))
lines.append("")
lines.append("（GDELT 公开变体另见 `six_rows_summary.json`：骨干 0.4333 / CP 0.4456 / DR 0.5492 / DSR 0.5563 / pure 0.5513 / Δ₂ +0.005065，"
             "Δ₃ VALID +0.007778，TEST 待跑完。）")
lines.append("")
lines.append("## 三、观察")
lines.append("")
lines.append("1. 骨干全部到位：0.6282→0.6429、0.6586→0.6916、0.2168→0.2832（同口径），与论文三格差 ≤0.001。")
lines.append("2. DSR 绝对值：ICEWS14 +0.0038、ICEWS05-15 +0.0046、GDELT/TCE −0.0022（同 n 口径下略降）。")
lines.append("3. Δ₂：ICEWS14 −0.0023、ICEWS05-15 −0.0071、GDELT/TCE +0.0010。缩水集中在 ICEWS 两格。")
lines.append("4. Δ₃：ICEWS14 −0.0016、ICEWS05-15 −0.0043、GDELT D-clean +0.0025（VALID 口径），与 Δ₂ 同向。")
lines.append("5. 被换掉骨干后「纯检索」变弱（0.6395→0.6374、0.6829→0.6608、0.4029→0.3997）——检索通道的强弱取决于骨干 key，"
             "不是简单随骨干变强而变强；这解释了为什么 ICEWS05-15 的最佳单源从 DR 变成 CP。")
lines.append("")

open("docs/换骨干前后对照_20261126.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
