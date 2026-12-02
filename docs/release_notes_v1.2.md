# Release v1.2 — rank-4000 第二骨干检查点

这一版只补两个检查点：把 TCompoundE 从仓库预设的 `rank=2000` 提到 `rank=4000`，
对应 2026-11-14 评审第 4 条（第二骨干偏弱）与 `docs/GPU实验计划_20261115.md` 的 P1。

> v1.0（主表复现）与 v1.1-server-archive（seed2 / rank 14000 / 多 seed）都与本版不重叠。
> 只想跑主表的人不需要下载本版；要复现 r6 稿件 §5.6 的容量对照表才需要。

## 为什么重训

仓库里 9 个 TCompoundE 检查点全部来自 `train_clean.py` 的预设 `rank=2000, lr=0.1, batch=1000`，
而 TeRDy 用的是 rank 6000 / 8000。表 7 里 TCompoundE 只有 0.6282 / 0.6586，比文献的
0.644 / 0.692 低，其中一部分原因是容量而非架构。把 rank 提到 4000 后 TEST 变成
0.6353 / 0.6699，缺口从 −0.0158 / −0.0334 缩到 **−0.0087 / −0.0221** ——
容量只解释其中约三分之一到一半。

## 协议（单变量）

只改 `--rank 2000 → 4000`，其余保持仓库 TCompoundE 预设：
`lr 0.1` / `batch 1000` / `emb_reg 0.005` / `time_reg 0.005` / `freq_reg 0` /
`max_epochs 400, min_epochs 100, patience 10, valid_every 5, min_delta 1e-4`；
VALID 用 `validation_filter.pickle`（防泄漏），seed 0。

## 资产

| 文件 | 大小 | 内含 |
|---|---:|---|
| `p1_r4000.tar.gz` | 658.6 MiB | `runs/tcompounde_ICEWS14_r4000_seed0/` 与 `runs/tcompounde_ICEWS05-15_r4000_seed0/`，各含 `best.pt` + `config.json` + `curve.jsonl` + `best.json` + `best_valid_ranks.npy` + `training_done.json` |

`last.pt` 未纳入（可在 `--resume` 时重训得到，且体积是 `best.pt` 的两倍）。

```bash
gh release download v1.2-r4000 -R anonymous/dsr-repro -D _assets_r4000
tar -xzf _assets_r4000/p1_r4000.tar.gz -C .
sha256sum -c SHA256SUMS_v1.2.txt      # 690,616,465 B, 02485747…
```

## 训练与评测数字

| 数据集 | 训练时长 | 收敛 epoch | best VALID | TEST（to_skip） | TEST（official） |
|---|---|---:|---|---|---|
| ICEWS14 | 413.5 s | 115 / 400 | 0.6410803 | 0.6353402 | 0.6320529 |
| ICEWS05-15 | 2755.2 s | 100 / 400 | 0.6691334 | 0.6699337 | 0.6667924 |

完整 H@1/3/10 与「与文献差距」的讨论见 `docs/P1结果_第二骨干rank4000_20261116.md`；
评测原始输出在 `results/local/tce_r{2000,4000}_{ICEWS14,ICEWS05-15}_test.json`。

复算：

```bash
python code/knn/eval_backbone_test.py --data data/ICEWS14 \
    --runtime code/backbone --run runs/tcompounde_ICEWS14_r4000_seed0 \
    --src code/knn --split test
```

## 与稿件的关系

r6 稿件 §5.6 明确把跨骨干结论限定为「本文已评测的两种容量配置」，不宣称 TCompoundE
在本仓库已达文献水平。预声明门（VALID ≥0.640 / ≥0.690）只有 ICEWS14 过门
（0.64108，仅高 0.0011），ICEWS05-15 差 0.0209 ⇒ 没有继续往 rank 8000/10000 走。
