# 公开划分 GDELT × TCompoundE：上机手册

目标：补上表 3 缺的那一行「GDELT（公开划分）/ TCompoundE」，口径与表内其余七行一致（三种子、全量 683,922 个评测方向、VALID-1 选参、TEST 只跑一次）。

## 0. 一句话状态

- 数据、代码、链条脚本已打包：`dsr_repro/dist/pub_tce_bundle.tar.gz`（**65,326,007 B / 75 成员**）。
- 本机已用 smoke 跑通训练路径（2 epoch，loss 6.22→6.03，无报错）。
- 本机做不了正式训练：TCompoundE rank2000 在 2.74M 条事实上一 epoch 就要十几分钟以上，4060 太慢。

## 1. 上机步骤

```bash
# 1) 传包（本地）
python scripts/remote_dsr.py put --local dist/pub_tce_bundle.tar.gz --remote /root/pub_tce_bundle.tar.gz
#    注意：远端目录必须先存在；put 报 FileNotFoundError 就是目录不存在

# 2) 远端解包并建 <root>/<DATASET> 视图
mkdir -p /root/dsr && cd /root/dsr
tar xzf /root/pub_tce_bundle.tar.gz
ln -sfn ../data/GDELT_public pubdata/GDELT
python -c "import json;print(json.load(open('pubdata/GDELT/metadata_clean.json'))['sizes'])"
#    => [500, 40, 500, 366]

# 3) 语法检查（务必）
bash -n scripts/_pub_tce.sh && echo SYNTAX_OK

# 4) 先量一 epoch 的真实耗时，再决定跑几个 seed（见 §3）
cd code/backbone && python train_clean.py --data ../../pubdata --dataset GDELT \
  --model TCompoundE --seed 99 --out ../../runs/_timing_probe --max-epochs 1 \
  --min-epochs 1 --valid-every 1 ; cd /root/dsr
#    日志里 elapsed_seconds 就是一 epoch 的秒数（含 VALID 评估，偏大）

# 5) 正式跑（tmux，先只跑 seed0）
tmux new-session -d -s pubtce 'cd /root/dsr && SEEDS="0" bash scripts/_pub_tce.sh > work/pub_tce_s0.log 2>&1'
#    看进度：tail -f work/pub_tce_s0.log ；结束时打印 PUB_TCE_DONE

# 6) seed0 判定通过后再补 seed1、2（复用已有 best.pt，不重训）
tmux new-session -d -s pubtce2 'cd /root/dsr && SKIP_TRAIN=0 SEEDS="1 2" bash scripts/_pub_tce.sh > work/pub_tce_s12.log 2>&1'
```

## 2. 链条做了什么（每个 seed）

1. `code/backbone/train_clean.py`：TCompoundE 原生配方 `rank=2000, lr=0.1, batch=1000, emb=0.005, time=0.005, freq=0`，`max_epochs 400 / min_epochs 100 / patience 10 / valid_every 5`，按 VALID MRR 存 `best.pt`。与 D-clean 的 `runs/tcompounde_GDELT_seed*` 完全同一配方，只换数据划分。
2. `dense_knn_gpu.py --stop_after_cache`：在公开 VALID / TEST 上建 k=512 邻居缓存（`--q_stride 1` = 全量 683,922 方向）。
3. `clean_eval.py --split valid`：192 格（3 个 (k,τ) × 8 个 γ_CP × 8 个 γ_DR）在 VALID-1 上选点。
4. `clean_eval.py --split test --picks <valid.json>`：用冻结配置跑 TEST 一次 + dump 逐查询排名。
5. 打乱值对照（`--shuffle_values`）与纯检索臂（`knn_only.py`）。

## 3. 时间与磁盘

| 阶段 | 3090 估算 | 依据 |
|---|---|---|
| 训练 1 seed | **1.6–2.5 h** | 2026-11-20 实测 **≈57 s/epoch**（RTX 3090、torch 2.4.0+cu121、2,736 step/epoch）⇒ 100 ep ≈ 1.6 h、150 ep ≈ 2.4 h |
| VALID 建缓存（全量） | ~47 min | 公开 GDELT 全量扫描实测 2,811–2,842 s |
| VALID 选参（192 格） | ~35 min | 162 格实测 29 min |
| TEST 建缓存 + 评测 | ~50 min | 扫描 ~47 min + 评测 ~2 min |
| 工作区磁盘 | 峰值 ~6 GB | 单个 nb 缓存 683,922×(512+512)×4 B ≈ 2.8 GB，用完即删 |

⇒ **单 seed ≈ 3.7–4.6 h（训练 + 评测）；三 seed ≈ 11–14 h**。三个 seed 的训练可以并行（GPU 只占 0.25 GB、利用率低，瓶颈在 CPU dataloader），并行后墙钟约 5 h。

## 4. 预声明判据（跑之前先定，避免事后挑）

- **G0 训练有效性**：三个 seed 都跑完且无 `Nonfinite loss/gradient`；best VALID MRR 均 > 0.28（D-clean 同骨干为 0.2107，公开划分因重叠会更高，这里只作荒诞性检查）。
- **G1 主判据**：`DSR − 最佳单源` 三 seed 同号且均值 **≥ +0.002**（D-clean 同骨干为 **+0.002480**）。
- **G2 通道有效性**：CP 边际（`DSR − DR 单源`）均值 > 0；打乱值对照 `DSR` 必须显著低于骨干。
- **G3 一致性**：与 D-clean 行同号（都为正）。若公开划分上转负，则写「增益依赖去重划分」，并在正文交待，不做任何调参挽救。

## 5. 跑完要拉回什么

```
results/local/pub_tce/s{0,1,2}_valid.json
results/local/pub_tce/s{0,1,2}_test.json
results/local/pub_tce/s{0,1,2}_test_pure.json
results/local/pub_tce/s{0,1,2}_test_shuffled.json
runs/tcompounde_GDELT_public_seed{0,1,2}/config.json + best.json
work/pub_tce_*.log
```

回本地后：

```bash
python scripts/summarize_pub_tce.py --seeds 0 1 2     # 出表 3 那一行
```

再改稿件：表 3 加一行、删掉 v18 那句「公开划分只列 TeRDy」的表注说明、`v13/qa.json` 与 `data/manifest.json` 同步。

## 6. 需要你先给的信息

新机器的 `host / port / user / password`（我这边 `scripts/remote_dsr.py` 用 `DSR_HOST/DSR_PORT/DSR_USER/DSR_PASS` 四个环境变量，传包、跑、取回都靠它）。

## 10. 结果与检查点归档（2026-11-21 完成）

三个种子都跑完，结果在 `results/local/pub_tce/`（`s{0,1,2}_{valid,test,test_shuffled,test_pure}.json` + `s{0,1,2}_test_ranks.npz`），已随 commit `2c7eb1b` 入库。

**TEST（n=683,922 方向，三种子均值±样本标准差）**

| 骨干 | CP 单源 | DR 单源 | DSR | 仅检索 | DSR−最佳单源 | CP 边际 |
|---|---|---|---|---|---|---|
| 0.3255±0.0002 | 0.3389±0.0001 | 0.5418±0.0001 | **0.5473±0.0001** | 0.5466±0.0001 | +0.0007±0.0001 | +0.0055±0.0001 |

三个种子独立在 VALID 选出的配置完全相同（k=128、τ=0.1、g_CP=5、g_DR=40、纯检索 128/0.1）。G1（DSR−最佳单源 ≥ +0.002）不通过；G2（CP 边际 >0 且打乱显著低）通过。形态是**检索通道接管排序**。

**检查点**：`Release v1.3-pubtce` 的 `pub_tce_ckpts.tar.gz`（43,454,797 B，sha256 `e9581245ef535c9e6e1497b21210c1b3bbbd25941c3f8200d0085c80c255c544`）含三个种子的 `best.pt`/`best.json`/`config.json`/`curve.jsonl`/`best_valid_ranks.npy`/`training_done.json`（不含 `last.pt`）。解包到仓库根即落到 `runs/`。
