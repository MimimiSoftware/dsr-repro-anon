# TCompoundE 按文献配置重训 + 五臂重跑：方案（2026-11-25）

## 0. 为什么必须整行重做

表 3 里 TCompoundE 那四行（ICEWS14 / ICEWS05-15 / GDELT-D-clean / GDELT-公开）目前用的都是
本项目早期的一套固定容量 preset（rank 2000 / lr 0.1 / batch 1000 / λu=λτ=0.005），
比 TCompoundE 原论文低 0.016～0.108。这不是"再训久点"能解决的，是维度/正则/学习率配置不同。

更关键的是：**骨干一换，邻居缓存、VALID 选出的 CP/DR 系数、所有臂的 MRR 全变**。
只替换骨干列会让同一行内 骨干/+CP/+DR/DSR/纯检索 互不自洽——正是评审 W1 抓的问题。
所以四个变体各三 seed，每行五臂必须整行重算。

## 1. 范围

| 变体 | 训练数据 | rank | lr | batch | epochs | λu | λτ |
|---|---|---|---|---|---|---|---|
| ICEWS14 | data/ICEWS14 | 6000 | 0.01 | 4000 | 400 | 0.01 | 0.01 |
| ICEWS05-15 | data/ICEWS05-15 | 8000 | 0.08 | 6000 | 100 | 0.002 | 0.1 |
| GDELT-D-clean | data/GDELT（去重划分） | 6000 | 0.35 | 2000 | 50 | 0.001 | 0.001 |
| GDELT-公开 | data/GDELT_public | 6000 | 0.35 | 2000 | 50 | 0.001 | 0.001 |

超参逐字取自 <https://github.com/nk-ruiying/TCompoundE> README「Reproducing results of TCompoundE」，
与论文附录的 λ 一致。数据划分与官方 `src_data` 逐行一致（见 `docs/TCompoundE文献复现标准_20261124.md`）。

每个（变体 × seed）跑：训练 → 评测 → 五臂（骨干 / +CP / +DR / DSR / 纯检索）+ 打乱对照 + 逐查询 rank dump。

## 2. 预声明判据

**骨干质量（第 3 节 P2 门禁用）**
- B1 ICEWS14 ≥ 0.639（文献 0.644）
- B2 ICEWS05-15 ≥ 0.687（文献 0.692）
- B3 GDELT-公开 ≥ 0.423（文献 0.433）
- B4 GDELT-D-clean ≥ 0.300（无文献值；旧 preset 0.217、同数据 TeRDy 0.331 为参照）
- B5 三 seed 同向、sd ≤ 0.005

**实现等价性（P0.5 门禁，先于 P2）**
- 官方 `learner.py` 单 seed 在 GDELT 公开划分上 ≥ 0.42
- 与我们的 `train_clean.py --hp-profile paper` 同 HP 单 seed 之差 ≤ 0.005

**五臂（P3/P4 判读）**
- 与既有协议完全一致：VALID-1 选 g、TEST 只评一次、`test_filter`、双向 filtered
- 净增益 = DSR − max(骨干, +CP, +DR, 纯检索)
- 若某行净增益转负或落进 sd 内：如实写，不换回旧检查点、不改判据

**未达标时**：不换表、不挪门槛；在附录写「按作者配置仍未完全复现」，并列出实测值与文献值。

## 3. 阶段与实测耗时（3090，已开始执行）

| 阶段 | 内容 | 实测/预计 |
|---|---|---|
| P0 | 上机：解包、torch 2.4.0+cu121、sklearn/scipy/tqdm | 已完成 |
| P0.5 | 官方 learner.py（GDELT 公开 s0）+ 我们的 GDELT 公开 s0 | 官方 ~65 s/ep×50、我们 ~65 s/ep×50 ⇒ 各 ~55–70 min |
| P1 | ICEWS14 s0（门禁） | 实测 **5.5 s/epoch**，400 ep ≈ 38 min |
| P2 | 其余 11 个骨干（ICEWS14 s1/2、05-15 s0–2、GDELT 两变体 s0–2） | ICEWS14 ~38 min/个、05-15 ~25–33 min/个、GDELT 两变体 ~46–56 min/个；3–4 路并行 ⇒ 3–4 h |
| P3 | ICEWS14 + ICEWS05-15 五臂（6 组） | 15 min + 40 min 每组 ⇒ ~2.75 h |
| P4 | GDELT 两变体五臂（6 组） | D-clean ~1.2 h/组、公开 ~2.2 h/组 ⇒ 串行 10 h、两路并行 ~6–7 h |
| P5 | 汇总、回传、Release v1.5 | ~20 min |
| P6 | 改稿 v20（表 3 四行、H@k、分桶、图、摘要） | ~3 h，零 GPU |

合计 GPU 约 14–16 h（按并行度），分两次租机最稳：第一段跑到 P3 结束，第二段跑 P4。

## 4. 对论文的影响（必须先接受）

1. 四行 TCompoundE 的骨干、+CP、+DR、DSR、纯检索 **全部数字都会变**，表 3 与相关正文全部重写。
2. 骨干变强后 DSR 的净增益**大概率显著缩小**。参照：GDELT/TeRDy 行 0.3276→0.4073（+0.08），
   而同数据 GDELT/TCompoundE 旧骨干 0.2168→0.4051（+0.19）——一旦骨干升到 0.40 以上，
   纯检索本身已接近 0.40，融合的空间被压缩。
3. 若某行净增益降到 sd 以内，论文的"六组合全部为正"表述不再成立，必须按实测改写；
   这时结论会变成"DSR 的增益取决于骨干留有多少空间"，与 §6.3 现有的骨干强度分析一致，
   但摘要与结论要跟着改。
4. 旧检查点（rank 2000 preset）保留在 `runs/tcompounde_*`，新检查点在 `runs/tcompounde_paper_*`，
   两批**不得混行**；表注写明新行是"按作者配置重训"。

## 5. 复现命令（服务器，`/root/dsr`）

```bash
# 骨干（v2 脚本支持四个变体，run 名与五臂脚本对齐）
LIST="ICEWS14 ICEWS05-15" SEEDS="0 1 2" bash scripts/_tce_paper_hp2.sh
LIST=GDELT_PUB          SEEDS="0 1 2" bash scripts/_tce_paper_hp2.sh
LIST=GDELT_DCLEAN       SEEDS="0 1 2" bash scripts/_tce_paper_hp2.sh

# 五臂
VARIANTS="ICEWS14 ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
VARIANTS=GDELT_DCLEAN SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
VARIANTS=GDELT_PUB    SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
```

产物：`runs/tcompounde_paper_*`、`results/local/paper_hp/*_test.json`、
`results/local/tce_paper/{变体}_s{seed}_{valid,test,test_shuffled,test_pure}.json` + `*_test_ranks.npz`。

## 6. 本轮纪律

- 未经用户同意**不 push GitHub**（用户 m29446）。
- 每 30 min 汇报一次（进程/epoch/唯一数字/异常）。
- 不在服务器上改正在运行的脚本（会破坏 bash 的按偏移续读）。
