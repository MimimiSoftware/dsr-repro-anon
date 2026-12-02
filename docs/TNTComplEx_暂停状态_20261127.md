# TNTComplEx 第三骨干：暂停状态（2026-11-27 09:50）

> 用户指令：「先暂定，保存好现在跑到哪里了，等着我再让你启动。」
> 已停止所有 GPU 作业（tmux `tntA`/`tntB` 已杀、无残留进程、GPU 1 MiB / 0%）。
> **服务器没有退租**，数据与检查点全部留在 `/root/dsr`。

## 一、服务器

| 项 | 值 |
|---|---|
| 地址 | `ssh -p 25766 root@i-1.gpushare.com`（密码见交接记录） |
| 代码目录 | `/root/dsr`（已含 TNTComplEx 全部补丁） |
| 环境 | `torch 2.4.0+cu121`、`numpy 1.26.4`、`sklearn 1.9.1`、`scipy 1.17.1` |
| 磁盘 | 22G / 30G（9.0G 可用） |
| GPU | RTX 3090 24 GB，空闲 |

## 二、阶段 F：保真与容量探针（已完成，结论已闭环）

| 配置 | TEST MRR | 说明 |
|---|---|---|
| rank 100 / lr 0.1 / 200 ep（论文小配置） | 0.534996 | VALID 从 ep95 完全平台 ⇒ 1.68 M 参数容量上限 |
| rank 500 / 100 ep | 0.606688 | 探针 |
| **rank 2000 / 100 ep** | **0.617989** | 落在预声明区间 [0.615, 0.625]，与论文 0.620 差 0.002 ⇒ **F1 重锚后通过** |
| rank 8000 / 100 ep（中途） | VALID 0.6255 @ep60 | 探针 |

⇒ 实现正确（另有 6 项数值契约自检：`score == get_queries @ get_rhs` 差 1.8e-19、零 `v^t` 退化为 TComplEx 差 0.0、`build_backbone` 三路分派正常）。

## 三、阶段 C：12 个骨干（已完成 10 个，2 个按计划未跑）

结果在 `results/local/paper_tnt/`（本地与服务器均有一份）。

| 变体 | rank | 已跑 seed | TEST MRR | 均值 |
|---|---|---|---|---|
| ICEWS14 | 6000 | 0,1,2 | 0.619188 / 0.619035 / 0.619498 | **0.619241 ± 0.000236** |
| ICEWS05-15 | 8000 | 0,1,2 | 0.681879 / 0.681143 / 0.681156 | **0.681392 ± 0.000421** |
| GDELT D-clean | 6000 | 0 | 0.313120 | 单 seed |
| GDELT 公开 | 6000 | 0 | 0.476199 | 单 seed |

判据：C1（ICEWS14 ≥0.60、ICEWS05-15 ≥0.65、GDELT 公开 ≥0.32）**全部通过**；C2（sd ≤0.005）**通过**。

**未跑的 2 个**：`GDELT_DCLEAN_seed1`（目录残留，无 best.pt，视为空）、`GDELT_PUB_seed1/2` —— 已按 2026-11-27 01:20 汇报中的方案降为 GDELT 只跑 seed0（单 epoch 4.5–9.4 min，3 seed 要 15–20 h）。若之后要补，命令见第五节。

骨干强度梯度（用于「Δ 随骨干变强而收缩」）：

| 数据集 | TeRDy | TCompoundE | **TNTComplEx** |
|---|---|---|---|
| ICEWS14 | 0.647 | 0.643 | **0.619** |
| ICEWS05-15 | 0.698 | 0.692 | **0.682** |
| GDELT D-clean | 0.3276 | 0.2863 | **0.3132** |
| GDELT 公开 | 0.4659 | 0.4333 | **0.4762**（反向：这一格 TNT 最强） |

## 四、阶段 C.5：五臂（**中断在这一步，0 个完成**）

- `tntA`（ICEWS14→ICEWS05-15，3 seed）09:27 首启因 `--backbone` choices 白名单未放开而失败；09:46 修好后重启，跑到 ICEWS14 s0 的 474 格 VALID 选参时被暂停。
- `tntB`（GDELT D-clean→公开，seed0）09:27 起，建库到 74%（3.42M/4.63M 条）时被暂停；**部分扫描不落盘，重跑要重建**。
- `results/local/tce_paper/` 下还没有任何 TNT 的 json。
- 已保留的邻居缓存（重跑会跳过建库）：
  - `work/fa_TNT_ICEWS14_s0_valid_nb.npz`（41 MB）
  - `work/fa_TNT_ICEWS14_s0_test_nb.npz`（41 MB）

## 五、恢复命令（服务器上执行，按顺序）

```bash
cd /root/dsr

# 1) 五臂：ICEWS 两格（3 seed）
tmux new-session -d -s tntA \
  'VARIANTS="TNT_ICEWS14 TNT_ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh > work/fa_tnt_A.log 2>&1'

# 2) 五臂：GDELT 两格（seed0）
tmux new-session -d -s tntB \
  'VARIANTS="TNT_GDELT_DCLEAN TNT_GDELT_PUB" SEEDS="0" bash scripts/_remote_five_arms.sh > work/fa_tnt_B.log 2>&1'

# 3) 配对消融③（五臂跑完后）
bash scripts/_iso_test.sh TNT_ICEWS14 "0 1 2"   # 需按 TNT 变体名适配，见下注
```

注：`_iso_test.sh` 目前按 TCompoundE 的 run 命名写死，接 TNT 时需把 `runs/tcompounde_*` 换成 `runs/tntcomplex_*`、`--backbone` 换成 `TNTComplEx`（补丁待写）。

估算（本轮实测）：ICEWS14 五臂 ≈ 10 min/seed；ICEWS05-15 ≈ 40 min/seed；GDELT D-clean ≈ 85 min（含两次建库）；GDELT 公开 ≈ 95 min。两条链并行 ⇒ 约 2.5–3 h 出全部五臂；配对消融 + 汇总 ≈ 1 h。

## 六、尚未做（暂停后要记得）

1. 五臂 4 变体（上节）。
2. 配对消融③（固定 K/τ/γ_DR、只关 γ_CP）的 TNT 版本。
3. 六行总表与「骨干强度 vs Δ」四变体梯度图（脚本 `_six_rows.py` 已有，需加 TNT 变体名）。
4. 全部结果写进 `docs/`（本轮尚未 push GitHub）。
5. `runs/tntcomplex_GDELTdclean_seed1/` 空壳目录可删。
6. 补丁清单（本轮改动的 24 个文件）应提交：`code/backbone/{models,regularizers,train_clean,eval_test}.py`、`code/knn/*.py` 中 13 处 `build_backbone` 化 + 8 处 argparse choices、`scripts/{_tnt_hp.sh,_tnt_probe.sh,_pack_tnt.py,_check_tnt.py,_patch_tnt*.py,_watch_gdelt_tnt.sh}`。

## 七、本地副本

- `dist/tnt_state.tgz`（67 KB）：已解包到本地 `results/local/paper_tnt/`（9 个 json）、`results/local/tnt_probe/`（2 个）、`runs/tntcomplex_*/`（config/best.json/curve/training_done）、`work/tnt_*.log`。
- 本地已跑通的 smoke 与 6 项契约自检：`scripts/_check_tnt.py`。
