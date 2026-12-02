# TCompoundE 文献配置重训（2026-11-24 准备稿）

## 1. 为什么重训

评审第 04 条要求"补一个更接近原论文的 TCompoundE"，我们此前只把 rank 从 2000 提到 4000，
学习率 / batch / 正则一个没动。2026-11-24 用户追问"为什么不和人家用一样的配置"，逐项核对后确认：

| 超参 | 我们此前所有 TCompoundE | 作者 README（ICEWS14 / ICEWS05-15 / GDELT） |
|---|---|---|
| rank | 2000 | **6000 / 8000 / 6000** |
| 学习率 | 0.1 | **0.01 / 0.08 / 0.35** |
| batch | 1000 | **4000 / 6000 / 2000** |
| max epoch | 400 | **400 / 100 / 50** |
| λ_u (emb_reg) | 0.005 | **0.01 / 0.002 / 0.001** |
| λ_τ (time_reg) | 0.005 | **0.01 / 0.1 / 0.001** |
| freq_reg | 0 | 0（TCompoundE 无此项）|

⇒ 旧检查点只能称"同容量对照骨干"，不可与文献值比较。本文件准备的是**可直接对表**的重训。

## 2. 划分核查（结论：不需要另找 31,961 那份 GDELT）

TCompoundE 论文 Table 1 写 `#Dev 31,961 / #Test 31,961`，但**它自己开源的 `src_data/` 不是这个数**。
直接下载官方仓库 `nk-ruiying/TCompoundE` 的 `src_data/{GDELT,ICEWS14,ICEWS05-15}/{train,valid,test}`
逐行计数：

| 数据集 | train | valid | test | 与本仓库 `data/` 是否一致 |
|---|---|---|---|---|
| GDELT（公开划分）| 2,735,685 | 341,961 | 341,961 | ✅ 完全一致 |
| ICEWS14 | 72,826 | 8,941 | 8,963 | ✅ 完全一致 |
| ICEWS05-15 | 368,962 | 46,275 | 46,092 | ✅ 完全一致 |

⇒ **论文表格里的 31,961 与作者自己发布的代码数据自相矛盾（疑为早期版本或笔误）**；
我们用的公开 GDELT（341,961 test / 683,922 方向）正是官方仓库那份，因此**三个数据集都能直接重训对表**，
无需再去找另一份 GDELT 划分。

⚠️ 一个必须写进表注的事实：公开 GDELT 的 TEST 里有 **86,737/341,961 = 25.36%** 的事实逐字出现在 TRAIN，
这是该划分自带的重复，文献数字同样受影响，比较时两组都受影响、口径相同。

## 3. 作者给出的复现命令（原文，含 D-clean 无关项）

```
python learner.py --dataset ICEWS14    --emb_reg 0.01  --time_reg 0.01  --learning_rate 0.01 --rank 6000 --batch_size 4000 --max_epochs 400
python learner.py --dataset ICEWS05-15 --emb_reg 0.002 --time_reg 0.1   --learning_rate 0.08 --rank 8000 --batch_size 6000 --max_epochs 100
python learner.py --dataset GDELT      --emb_reg 0.001 --time_reg 0.001 --learning_rate 0.35 --rank 6000 --batch_size 2000 --max_epochs 50
```

## 4. 本仓库的实现改动

- `code/backbone/train_clean.py`
  - 新增 `PAPER_TCE` 常量，逐字照抄上表三行；
  - 新增 `--hp-profile {preset,paper}`：`preset`（默认）保持历史行为（rank 2000 …），
    `paper` 使用 `PAPER_TCE[dataset]`。`--rank` 仍然可覆盖两者。
  - 训练结束写 `training_done.json`（`reason` / `convergence_verified`），用于区分"跑满上限"与"早停"。
- `code/backbone/eval_test.py`（已有，本轮回填了注释）
  - TEST 双向 filtered MRR / H@1,3,10，同时报两张过滤表：
    `test_filter`（TRAIN+VALID+TEST，与文献一致）与 `to_skip`（随数据发布的旧表）。
    **对表统一用 `test_filter`。**
- `scripts/_tce_paper_hp.sh`：9 个 run（3 数据集 × seed 0/1/2）串行训练 + 评测，带产物断言与失败即退。
  GDELT 自动指向公开划分（`pubdata/GDELT -> ../data/GDELT_public`）。
- `scripts/summarize_paper_hp.py`：汇总成"数据集 / seeds / rank / MRR±sd / H@k / 文献值 / gap"一行。

## 5. 时间预算（本机 RTX 4060 Laptop 实测 + 外推）

本机实测（`--hp-profile paper --dataset ICEWS14 --max-epochs 2`，峰值显存 **3.49 GB**，8 GB 可跑）：

- ICEWS14：**21 s/epoch**（rank 6000、batch 4000、19 step/epoch）⇒ 400 epoch ≈ **2.3 h/seed**

按 batch×实体数折算（3090 通常再快 1.2–1.8×）：

| 数据集 | 每 epoch 估计 | epoch | 单 seed | 三 seed |
|---|---|---|---|---|
| ICEWS14 | 21 s（实测 4060）| 400 | ≈2.3 h | ≈7 h |
| ICEWS05-15 | 40–70 s | 100 | ≈1.1–1.9 h | ≈3.5–6 h |
| GDELT | 20–40 s | 50 | ≈0.3–0.6 h | ≈1–1.8 h |

⇒ **单张 3090 串行约 12–15 h**；若三条链并行（显存/CPU 都够）约 **5–7 h**。
建议顺序：先 `ICEWS14 seed0`（≈1.5–2 h）看是否到 0.64 量级，达标再放三 seed 全量。

## 6. 预声明判据（先写死，避免事后挪门槛）

对表口径统一为 `test_filter`、双向、TEST 全量：

| 数据集 | 文献值 | 达标线（TEST MRR）| 说明 |
|---|---|---|---|
| ICEWS14 | 0.644 | **≥ 0.635**（≥ 文献 −0.01）| 划分与文献完全一致 |
| ICEWS05-15 | 0.692 | **≥ 0.685** | 同上 |
| GDELT | 0.433 | **≥ 0.420** | 同上（341,961 test，与官方 src_data 一致）|

- 达标 ⇒ 用新检查点替换表 3 的 TCompoundE 行，并在表注写"按作者 README 配置重训，test_filter 口径"。
- 未达标（差 >0.01）⇒ **如实写"按作者公开配置仍未复现"**，保留旧 preset 行并标"同容量对照"，
  绝不改数字、不挪门槛。
- 每个数据集的三 seed 必须同号；单 seed 达标不算。

## 7. 上机步骤

```bash
# 0) 环境（torch 2.4.0+cu121，与历史 TCompoundE run 一致）
pip3 install --no-cache-dir "torch==2.4.0" "numpy==1.26.4" \
  --index-url https://download.pytorch.org/whl/cu121

# 1) 数据：本仓库 data/{ICEWS14,ICEWS05-15,GDELT_public} 即可，脚本自动建 pubdata/GDELT 软链

# 2) 先跑单个数据集单 seed 验证
DS_LIST=ICEWS14 SEEDS="0" bash scripts/_tce_paper_hp.sh

# 3) 达标后放全量（建议三条链并行时按数据集拆开）
DS_LIST=ICEWS14 SEEDS="0 1 2" bash scripts/_tce_paper_hp.sh
DS_LIST=ICEWS05-15 SEEDS="0 1 2" bash scripts/_tce_paper_hp.sh
DS_LIST=GDELT SEEDS="0 1 2" bash scripts/_tce_paper_hp.sh

# 4) 汇总
python scripts/summarize_paper_hp.py
```

产物：`runs/tcompounde_paper_{DS}_seed{S}/`（`best.pt` / `best.json` / `config.json` / `curve.jsonl` /
`training_done.json` / `best_valid_ranks.npy`）与 `results/local/paper_hp/{DS}_s{S}_test.json`。
回传后按 Release 惯例打包（含 `best.pt`、不含 `last.pt`）。

## 8. 与旧结果的关系

- 旧的 9 个 `runs/tcompounde_{GDELT,ICEWS05-15,ICEWS14}_seed{0,1,2}` **保留不动**，
  它们是 D-clean 组合表里的"同容量第二骨干"，结论（弱骨干上检索接管）只依赖相对关系。
- 新 run 命名统一带 `_paper_`，避免与旧 run 混淆；两批**不得混入同一行**。
- 若新 run 达标，表 3 的 TCompoundE 行换成新值后，D-clean 六组合表的骨干数值口径需在附录说明差异来源。
