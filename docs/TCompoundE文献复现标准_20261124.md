# TCompoundE 文献复现：指标、源代码核查与达标标准

> 用途：在把论文表 3 的第二骨干（TCompoundE）换成「按作者配置重训」的版本之前，先把**文献到底报了什么、代码到底怎么跑、我们要达到什么**钉死。
> 日期：2026-11-24

## 1. 论文与出处

- 论文：*Simple but Effective Compound Geometric Operations for Temporal Knowledge Graph Completion*，ACL 2024 (Long)，pp. 11077–11090，[aclanthology.org/2024.acl-long.596.pdf](https://aclanthology.org/2024.acl-long.596.pdf)；预印本 [arXiv:2408.06603](https://arxiv.org/abs/2408.06603)。
- 代码：<https://github.com/nk-ruiying/TCompoundE>（已 clone 到本机核对，见 §3）。

## 2. 论文报告的指标（Table 2，TEST，filtered，双向平均）

| 模型 | ICEWS14 MRR / H@1 / H@3 / H@10 | ICEWS05-15 | GDELT |
|---|---|---|---|
| **TCompoundE** | **0.644 / 0.561 / 0.694 / 0.795** | **0.692 / 0.612 / 0.743 / 0.837** | **0.433 / 0.347 / 0.469 / 0.595** |

原文关键句（逐字）：

- 「We report the average results on the test set for **five runs**.」⇒ 三个数字都是 **5 次运行的平均**。
- 「ALL results are taken from the original papers.」（Table 2 caption，指基线行；TCompoundE 行即本文自报）
- 「we assess the ranking quality … computing all possible substitutions for both the head and tail entities … We then **filter out other correct quadruples**.」⇒ 标准 filtered 协议（to_skip 全已知答案），双向各算一次再平均。
- 超参（README「Reproducing results of TCompoundE」逐字，λ 值取自论文附录）：

| 数据集 | rank | lr (Adagrad) | batch | max_epochs | λu (N3) | λτ (time reg) |
|---|---|---|---|---|---|---|
| ICEWS14 | 6000 | 0.01 | 4000 | 400 | 0.01 | 0.01 |
| ICEWS05-15 | 8000 | 0.08 | 6000 | 100 | 0.002 | 0.1 |
| GDELT | 6000 | 0.35 | 2000 | 50 | 0.001 | 0.001 |

## 3. 源代码核查结论

仓库只有 9 个文件（`learner.py` 5.3 KB、`models.py` 9.9 KB、`datasets.py` 5.1 KB、`optimizers.py`、`regularizers.py`、`process_{icews,gdelt}.py`、`requirements.txt`、`README.md`）+ `src_data/`。**没有 results/ 目录、没有日志、没有 seed 参数、没有预训练检查点。**

从 `learner.py` / `datasets.py` 读出的训练与评测事实（这些构成我们的复刻基准）：

1. `get_train()` **把训练集翻倍**：复制一份 `(o, r+R, s)` 作为逆关系事实一并训练（对应论文 Eq.9 的 reciprocal learning）。
2. 损失：`L = L_u + λu·N3 + λτ·Lambda3`，N3 作用于 `(e_s, T_r̂τ·S_r̂τ, e_o)` 三处，Lambda3 作用于时间嵌入相邻差。
3. 优化器：**Adagrad**（`optim.Adagrad(model.parameters(), lr=learning_rate)`）。
4. 验证：每 `valid_freq=5` epoch 在 valid 上评一次（同样 filtered、双向）；**patience=10 次验证不升即停**（≈50 epoch）；只在刷新 best 时 `torch.save(model.pkl)`。
5. 最终：加载 best-valid 权重，TEST 只评一次。
6. 评测用 `to_skip[m]`（m∈{rhs,lhs}）做过滤，`batch_size=500`，`ranks = get_ranking(...)`，`MRR = mean(1/rank)`、`H@k = mean(rank<=k)`，最后 `avg_both` 对 lhs/rhs 取平均。
7. **代码里没有 `--seed`**，五次运行靠不同随机初始化。

## 4. 数据核对：论文 Table 1 有一处笔误

官方 `src_data/` 逐行计数：GDELT train **2,735,685** / valid **341,961** / test **341,961**；ICEWS14 72,826 / 8,941 / 8,963；ICEWS05-15 368,962 / 46,275 / 46,092。
与本地 `data/GDELT_public`、`data/ICEWS14`、`data/ICEWS05-15` **逐行一致**。

但论文 Table 1 写 GDELT `#Dev = #Test = 31,961` —— 与作者自己开源的代码数据（341,961）矛盾，且 31,961 恰是 341,961 少一位。**判定为排版笔误**，我们的 0.433 参照值对应 341,961 那一份。

## 5. 我们当前 TCompoundE 与文献的差距（旧 preset）

旧 preset 全部是 `rank 2000 / lr 0.1 / batch 1000 / λu 0.005 / λτ 0.005 / 400 ep`，与作者配置完全无关：

| 数据集 | 我们（TEST filtered 双向） | 论文 | 差距 |
|---|---|---|---|
| ICEWS14 | ≈0.628 | 0.644 | −0.016 |
| ICEWS05-15 | ≈0.659 | 0.692 | −0.033 |
| GDELT（公开） | 0.3255 | 0.433 | −0.108 |

⇒ 旧检查点只能称「同容量对照骨干」，**不得**与文献值同表比较。

## 6. 复现标准（Standard）：什么算「复现了作者配置」

**S1 数据**：用官方 `src_data/` 的三个划分（= 本地 `data/GDELT_public`、`data/ICEWS14`、`data/ICEWS05-15`）；过滤表用 `to_skip`（= 论文口径：filtered by all known answers）。
**S2 超参**：逐字用 §2 表格；Adagrad；rank/batch/epoch/λ 一项不许改。
**S3 训练细节**：逆关系数据增强、N3 + Lambda3、valid 每 5 epoch、patience 10 次验证。
**S4 评测**：TEST filtered、双向平均、MRR + H@1/3/10，best-valid 权重，只评一次。
**S5 随机性**：论文是 5 次运行平均；我们报 **3 个 seed 的均值 ± 样本标准差**，并同时报单 seed 最好/最差；与论文比较时在表注写明「3 runs vs 5 runs」。
**S6 两批不混行**：新骨干统一 `runs/tcompounde_paper_*`；旧 preset 检查点即使数字更好看也不进表。

## 7. 达标判据（先定死，不看结果改）

| 判据 | 含义 | 值 |
|---|---|---|
| **B1** | ICEWS14 三 seed 均值 | **≥ 0.639**（论文 0.644，容差 −0.005） |
| **B2** | ICEWS05-15 三 seed 均值 | **≥ 0.687**（论文 0.692） |
| **B3** | GDELT 公开 三 seed 均值 | **≥ 0.423**（论文 0.433，容差 −0.010） |
| **B4** | GDELT D-clean 三 seed 均值 | **≥ 0.300**（无文献值；旧 preset 0.217、TeRDy 0.331 为参照） |
| **B5** | 三 seed 同向且 sd | sd ≤ 0.005，且无 seed 低于线 0.005 以上 |

未达标 ⇒ 不换表、不挪门槛，按「按作者配置仍未完全复现」如实写入附录（附件里给实测值与 gap）。

## 8. 必须先做的实现等价性检查（P0.5，1.5 h）

风险：我们训练用的 `code/backbone/train_clean.py` 是对官方代码的重实现，未必逐位等价。若不做这一步，跑了 17 小时后拿到 0.62X 就无法判断是「HP 不对」还是「实现不对」。

做法（用最便宜的 GDELT，50 epoch）：

1. 用**官方 `learner.py`** 在 GDELT 公开划分上训 1 个 seed（`--dataset GDELT --emb_reg 0.001 --time_reg 0.001 --learning_rate 0.35 --rank 6000 --batch_size 2000 --max_epochs 50`），TEST 评测。
2. 用我们的 `train_clean.py --hp-profile paper` 同数据同 HP 训 1 个 seed，TEST 评测。
3. 判据：官方单 seed ≥0.42（证明「官方代码 + 本机环境 + 我们的数据」这套是通的）；两者差距 ≤0.005（证明我们的实现等价）。
4. 通过后，ICEWS 两套一律用我们的实现（检查点能直接进 kNN 五臂管线，省掉 state_dict 转换）。
5. 官方也复现不出 0.433 ⇒ 先查口径（数据/过滤表/评测），**不在错口径上烧机时**。

## 9. 与后续方案的关系

- 只有 §6–§8 全部通过，才允许用新骨干替换表 3 的两行 ICEWS + 两行 GDELT，并**重跑五臂**（骨干一换，邻居缓存、VALID 选出的 CP/DR 系数、所有臂 MRR 全变，只改骨干列会造成行内不自洽）。
- 预期后果：GDELT/TCompoundE 的净增益（现 +0.19）会大幅缩小；若表 3 出现「非全正」，按实测改写结论，不保留旧数。
