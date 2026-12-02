# TNTComplEx 第三骨干：完整实验计划

日期：2026-11-26　状态：**待用户批准，未开跑**

---

## 0. 这份实验回答什么、不回答什么

**要回答**：「DSR 的净增益随骨干变强而单调收缩」这个规律，是**特定架构（TCompoundE）的现象**，还是**跨架构可复现的结构性现象**？

**不回答**：「更强骨干上还有没有收益」。所有公开可复现的第三骨干都比我们已训好的 TCompoundE 弱（见 §1 表），要回答那个问题得用同族的 FMSM@14000（ICEWS14 0.6516）或等更强的已发表模型。

**在论文里的位置**：表 3 从 6 行扩到 9 行（+TNTComplEx 三组合）；图 4「净增益 vs 骨干强度」从两组点变成三组；§6.3 从「两个骨干」升级为「三个骨干、三个强度档位、同一单调趋势」。

---

## 1. 为什么选 TNTComplEx

TeRDy 论文 Table 2（已有文献值，可直接对表）：

| 骨干 | ICEWS14 | ICEWS05-15 | GDELT | 备注 |
|---|---|---|---|---|
| RotateQVS | 0.591 | 0.633 | 0.270 | 四元数旋转，实现另一套几何 |
| TComplEx | 0.610 | 0.660 | 0.340 | TNTComplEx 的退化版本 |
| BoxTE | 0.613 | 0.667 | 0.352 | box embedding，接口复杂 |
| **TNTComplEx** | **0.620** | **0.670** | **0.349** | **选定** |
| ChronoR | 0.625 | 0.675 | — | GDELT 无文献值 |
| TeAST | 0.637 | 0.683 | 0.371 | Python 2 代码，见 §9 |
| 我们 TCompoundE（rank4000） | 0.635 | 0.670 | — | 已有 |
| 我们 TCompoundE（作者配置） | 0.643 | 0.692 | 0.433 | 已有 |
| TeRDy（我们复现） | 0.647 | 0.698 | 0.466 | 已有 |

选它的四条理由：

1. **三数据集都有文献值**（0.620 / 0.670 / 0.349），可以逐格对表，不用「无法判断复现是否到位」。
2. **模型族与已有骨干不同**：TCompoundE 是几何操作复合（旋转+缩放），TNTComplEx 是张量 CP 分解 + 时间模调制。跨族验证比同族再换一个更有说服力。
3. **实现成本最低**：公式只有一行（§2），参数共享，无额外超参（对比 DE-SimplE 的 γ）；约 150 行 PyTorch，不需要移植任何第三方代码。
4. **与 DSR 的接口天然吻合**：它本身就有「查询向量 × 候选矩阵」的双线性形式，`get_queries` / `get_rhs` 与现有两个骨干同构（§3）。

---

## 2. 模型规格

### 2.1 打分函数（论文 Eq. 6，已核对 ar5iv 原文）

$$\hat{X}_{i,j,k,l} = \mathrm{Re}\left(\left\langle u_i,\; v^t_j \odot t_l + v_j,\; \overline{u_k}\right\rangle\right)$$

- $u_i, u_k \in \mathbb{C}^d$：主体 / 客体实体嵌入（**共享同一张表**）
- $v^t_j, v_j \in \mathbb{C}^d$：关系的时间分量 / 非时间分量（$4|P|$ 个复数向量，含逆关系）
- $t_l \in \mathbb{C}^d$：时间戳嵌入

等价地：`TComplEx（时变关系项）+ 一个非时变关系项`，两项**共享实体参数**。

在仓库的半维实表示下（`rank = d`，嵌入宽度 `2d`，前 `d` 维实部、后 `d` 维虚部），

```
a  = (ar, ai)            # u_s
b  = (br, bi)            # v_t[r] * t[l] + v[r]      (复数逐元素乘加)
o  = (or, oi)            # u_o
score = Σ_k [ ar·br·or + ar·bi·oi + ai·br·oi − ai·bi·or ]
```

### 2.2 查询/候选分解（DSR 需要的接口）

$$q = a \odot b \quad\Rightarrow\quad q_{re} = a_r b_r - a_i b_i,\;\; q_{im} = a_r b_i + a_i b_r$$

$$\mathrm{score} = \mathrm{Re}\langle q, \overline{u_o}\rangle = q_{re}\cdot o_{re} + q_{im}\cdot o_{im}$$

⇒ `get_queries` 返回 `[B, 2d]` 的 `cat([q_re, q_im])`；`get_rhs` 返回实体表前 `2d` 行的转置 `[2d, chunk]`。**与现有 `TeRDy` / `TCompoundE` 的 `get_queries → [B,2d]`、`get_rhs → [2d, chunk]`、`score = q @ W` 完全同构** ⇒ DSR 侧零改动。

### 2.3 损失与正则（论文 Eq. 2 / 8 / 9）

- 损失：**1-vs-all 交叉熵**（`pred` 对所有实体做 softmax，gold 为客体 id）——与仓库现有训练循环一致。
- 嵌入正则（Eq. 8）：$\Omega^3=\frac13\left(2\|u_i\|_3^3+2\|u_k\|_3^3+\|v^t_j\odot t_l\|_3^3+\|v_j\|_3^3\right)$
- 时间平滑（Eq. 9）：$\Lambda_p(T)=\frac{1}{|T|-1}\sum_{i}\|t_{i+1}-t_i\|_p^3$ —— 仓库已有 `Lambda3`，可直接复用。
- 传统数据增广：训练集加逆关系（仓库 `directions()` 已做）。

### 2.4 参数量（决定 rank 怎么选）

$$\text{TNTComplEx} = 2d\left(|E| + |T| + 4|P|\right),\qquad \text{TCompoundE} = 2d\left(|E| + |T| + 2|P|\right)$$

ICEWS14（|E|=7128, |P|=230, |T|=365）在 $d=6000$ 时：TNTComplEx ≈ **101 M**，TCompoundE ≈ **96 M** ⇒ 同容量档。ICEWS05-15 用 $d=8000$ 时两者分别 ≈ 190 M / 180 M。GDELT（|E|=500）用 $d=6000$ 时 ≈ 31 M / 30 M。

---

## 3. 实现清单

### 3.1 新增代码（约 220 行）

| 文件 | 改动 |
|---|---|
| `code/backbone/models.py` | 新增 `class TNTComplEx(TKBCModel)`：`__init__`（实体表 2d、`v_t` 2d、`v` 2d、时间 2d）、`has_time()=True`、`score(x)`、`forward(x)`（返回 `(pred, factors4, time_weight)`）、`get_rhs`、`get_queries`；末尾加 `def build_backbone(name, sizes, rank)` 统一分派 |
| `code/backbone/regularizers.py` | 新增 `class OmegaTNT(Regularizer)`：按 Eq. 8 的四项系数 `(2,2,1,1)/3` 加权，`/batch` |
| `code/backbone/train_clean.py` | `--model` 增加 `TNTComplEx`；新增 `TNT_HP`（§4.1）；`er` 与模型构造各加一个分支（3 行） |
| 13 处 `if backbone == "TeRDy" else TCompoundE` | 全部改成 `build_backbone(args.backbone, sizes, rank)`：`tkg_knn.py:292`、`clean_eval.py:136`、`dense_knn_gpu.py:156`、`dense_knn_stream.py:67`、`dense_knn_retune.py:69`、`cp_only.py:105`、`dr_only.py:104`、`cp_dr_lean.py:142`、`cache_scores.py:99`、`bucket_ranks.py:123`、`diag_filter_leak.py:60`、`eval_test.py:26`、`eval_backbone_test.py:50` |
| `scripts/_tnt_hp.sh` | 12 个骨干训练 + 评测（复用 `_tce_paper_hp2.sh` 结构，`--model TNTComplEx`） |
| `scripts/_check_tnt.py` | 数值契约自检（§3.3） |

### 3.2 `forward` 的返回契约（现有训练循环要求）

`train_clean.py:43` 的用法是 `pred, factors, tvec = model(b)[:3]`，`loss = CE(pred, b[:,2]) + er(factors) + tt(tvec)`。因此：

- `pred`：`[B, |E|]`，`(q @ W).float()`，**不要 `.half()`**（现有两个骨干都 float32）
- `factors`：4 元组 `(abs(u_i), abs(u_k), abs(v^t_j ⊙ t_l), abs(v_j))`，交给 `OmegaTNT`
- `tvec`：`self.embeddings[3].weight`，交给 `Lambda3`
- 无第 4 个返回值（无频率正则）

### 3.3 数值契约自检（跑实验前必须过）

`scripts/_check_tnt.py`，五条全过才开跑：

1. `score(x)` 与 `(get_queries(x) @ get_rhs(chunk))` 在 8 条随机事实上逐元素差 **≤ 1e-5**（这是 DSR 正确性的前提）；
2. `forward` 的 `pred` 与 `score` 展开到全实体后差 **≤ 1e-5**；
3. 四个正则项与 `Lambda3` 输出有限、非负；
4. 时间无关退化检查：把所有 `v^t` 置零 ⇒ 分数等于纯 TComplEx 项（解析式手算对拍）；
5. `--smoke` 跑 2 epoch 无 `FloatingPointError`、显存 < 6 GB。

---

## 4. 超参决策（两段式，先保真再扩容量）

### 4.1 两段式设计

**阶段 F（保真，先决条件，约 40 min）**：ICEWS14 + 1 seed + 论文自身配置，验证实现正确。

| 参数 | 值 | 依据 |
|---|---|---|
| rank $d$ | 100 | 论文代码默认量级；`tkbc` 用 `--rank 100` 起 |
| lr | 0.1 | 论文用 Adagrad，`tkbc` 默认 0.1 |
| batch | 1000 | 同上 |
| λ_emb（Eq.8） | 0.01 | 论文 ICEWS14 附件表量级 |
| λ_time（Eq.9） | 0.01 | 同上 |
| epochs | ≤ 200（VALID 每 5、patience 10 次） | 与仓库骨干同协议 |

**判据 F1**：TEST MRR ∈ **[0.615, 0.625]**（论文 0.620 ± 0.005）。
- 通过 ⇒ 实现正确，进阶段 C。
- 不通过 ⇒ 最多调 2 次（先查 reg 权重、再查 lr），仍不通过就**停止并报告**，不进入阶段 C（累计成本上限半天）。

**阶段 C（容量对齐，正式实验）**：四个变体 × 3 seed，rank 与另外两个骨干同档。

| 变体 | rank $d$ | lr | batch | epochs |
|---|---|---|---|---|
| ICEWS14 | 6000 | 0.1 | 4000 | 200 |
| ICEWS05-15 | 8000 | 0.08 | 6000 | 100 |
| GDELT 公开 | 6000 | 0.35 | 2000 | 50 |
| GDELT 事实互斥 | 6000 | 0.35 | 2000 | 50 |

> lr 与 batch 抄我们 TCompoundE 的作者配置（同优化器 Adagrad、同数据规模），rank 与它同档 ⇒ 「同容量第三骨干」。**lr 不再单独调**（避免又变成调参实验）；若阶段 C 的首个 seed 明显欠拟合（VALID 曲线未饱和）才允许在 `{0.05, 0.1, 0.2}` 里选一次，且只按 VALID 选。

### 4.2 判据（预声明，写进文档后不改）

| 编号 | 内容 | 门槛 |
|---|---|---|
| F1 | 保真：ICEWS14 阶段 F 的 TEST | ∈ [0.615, 0.625] |
| C1 | 容量：三 seed TEST 均值 | ICEWS14 ≥ 0.60、ICEWS05-15 ≥ 0.65、GDELT 公开 ≥ 0.32 |
| C2 | 稳定性：三 seed 标准差 | ≤ 0.005 |
| D1 | 五臂可跑：逐查询 rank dump、打乱对照 | 全部产出，打乱 MRR ≪ 骨干 |
| **结论口径** | 无论 Δ 正负都照实写 | 若 Δ 随骨干强度继续单调收缩 ⇒ 支持跨架构规律；若不收缩 ⇒ 说明规律限于 TCompoundE 族，如实降级表述 |

**不允许**：为提高 Δ 去调 K/τ 网格、改 VALID 切分、放宽正则、按 TEST 选配置。

---

## 5. 实验流程与时间

| 步 | 内容 | 机时 | 累计 |
|---|---|---|---|
| 0 | 代码实现 + 数值契约自检（本机 4060 可跑 smoke） | 3–4 h 工程 | — |
| 1 | 阶段 F：ICEWS14 1 seed 保真 | 0.7 h | 0.7 h |
| 2 | 阶段 C-骨干：4 变体 × 3 seed（3 条链并行） | 2.5–3.5 h | ≈4 h |
| 3 | 五臂：ICEWS 两格（3 seed × 2） | 2.5 h | ≈6.5 h |
| 4 | 五臂：GDELT 公开 + D-clean（3 seed × 2，两链并行） | 4–5 h | ≈11 h |
| 5 | 配对消融③（固定配置只关 CP）+ H@k + 分桶 | 1.5 h | ≈12.5 h |
| 6 | 汇总、写文档、改表 3/图 4、重编 PDF | 2–3 h（可离线） | — |

**GPU 总计 ≈ 12–13 h**（一张 3090；按上次实测：ICEWS14 五臂 15 min/seed、ICEWS05-15 40 min/seed、GDELT 公开 2.2 h/seed、D-clean 1.2 h/seed、单次建库 42 min）。建议分两次租：工程 + 阶段 F 一次（本机也能做 F），正式跑一次 12 h。

**磁盘**：GDELT 临时矩阵峰值约 15 GB，30 GB overlay 够用但需跑完即删；ICEWS05-15 每 seed 2×3.4 GB，需串行。

---

## 6. 风险与对策

| 风险 | 概率 | 影响 | 对策 |
|---|---|---|---|
| 1-vs-all 全实体 softmax 在 GDELT 上 OOM（|E|=500 不是问题，ICEWS05-15 |E|=10488 × batch 6000 = 63 M float32 = 252 MB，可接受） | 低 | 已核算；batch 6000 下 pred 矩阵 252 MB |
| 阶段 F 复现不到 0.620 | 中 | 阻断 | 上限半天 + 2 次调试，超时即停并报告；不带着错实现烧 GPU |
| 阶段 C 三 seed 方差大 | 低 | 结论不稳 | 预声明 C2 ≤0.005；超出则如实写，不加 seed 追结果 |
| TNTComplEx 反而**强于** TeRDy（rank 6000 可能 >0.647） | 中 | 改变叙事（变成「更强骨干上 Δ 是否继续缩」） | 这是**好消息**：正好补上目前缺的「更强骨干」点；若发生则加一格 TeRDy 对照 |
| 第三骨干 Δ 不收缩 | 低-中 | 削弱论文主张 | 预声明：照实写「规律限于 TCompoundE 族」并保留原有两张骨干表 |

---

## 7. 交付物

1. **代码**：`TNTComplEx` 类 + `OmegaTNT` + `build_backbone` 统一分派（顺带消掉 13 处重复分支）+ 三个脚本。
2. **数据**：`results/local/paper_tnt/`（12 骨干）+ `results/local/tnt_arms/`（五臂 json + rank dump）+ `runs/tntcomplex_*`（元数据）。
3. **文档**：`docs/TNTComplEx复现与第三骨干_2026112x.md`（保真结果、容量结果、五臂、Δ 梯度、与 TeRDy/TCompoundE 的对比）。
4. **稿件**（待用户批准后改）：表 3 → 9 行；图 4 → 三组；§6.3 措辞升级；附录加 TNTComplEx 配置与保真对照。
5. **GitHub**：新 commit + 新 Release（检查点按 2 GiB 上限拆包，沿用 `_up_v14b.sh` 的做法）。

---

## 8. 复现命令（计划中，尚未执行）

```bash
# 0) 自检
python3 scripts/_check_tnt.py --smoke
# 1) 保真
LIST=ICEWS14_FID SEEDS="0" bash scripts/_tnt_hp.sh
# 2) 容量
LIST="ICEWS14 ICEWS05-15 GDELT_PUB GDELT_DCLEAN" SEEDS="0 1 2" bash scripts/_tnt_hp.sh
# 3) 五臂
VARIANTS="ICEWS14 ICEWS05-15 GDELT_PUB GDELT_DCLEAN" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
# 4) 配对消融③ + 汇总
bash scripts/_iso_test.sh ICEWS14 "0 1 2" && python3 scripts/_six_rows.py
```

---

## 9. 备选：为什么不是 TeAST（如果之后仍想补「最新基线」）

- TeAST = **ACL 2023**（[aclanthology 2023.acl-long.862](https://aclanthology.org/2023.acl-long.862/)），是 TeRDy 论文表里最新的对比方法；官方代码 `dellixx/TeAST` 是 **Python 2**。
- 它三格（0.637 / 0.683 / 0.371）**全都低于**我们已训好的 TCompoundE（0.643 / 0.692 / 0.433）⇒ 换不来「更强骨干」这个关键点，只能再加一个中等强度点。
- 工程风险：py2→py3 + 数据格式 + 评测协议 + 阿基米德螺旋几何的查询向量提取，任一处卡住就是一天。
- 折中方案（若用户坚持）：先 hack 跑通 py3 + ICEWS14 单格 1 seed（半天 + 3 h），判据 |MRR − 0.637| ≤ 0.003，过了再决定是否扩。

---

## 10. 需要用户拍板的三件事

1. **rank 口径**：同意「同容量」（ICEWS14 $d$=6000、05-15 $d$=8000）还是「先复现文献值」（$d$=100）？
   —— 我建议：**阶段 F 用 100 保真，阶段 C 用同容量**（本文档即此方案）。
2. **机器**：新租 3090（约 12–13 h）还是先用现有服务器？（上一台 `i-1.gpushare.com:25766` 目前仍开着、GPU 空闲。）
3. **改稿时机**：实验全跑完一次性改（推荐），还是先出保真结果看方向？
