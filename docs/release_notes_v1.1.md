# Release v1.1 — 服务器侧离线归档

v1.0 只放了主表（表 3 六组合）复现所需的 4 个数据划分与 11 个 checkpoint。
这一版补齐**只存在于那台 3090 pod、GitHub 上原本没有的**产物，所以那台机器可以直接退租。

> 两版资产不重叠。跑主表只需要 v1.0；要复算 seed 方差、rank 14000 对照、
> TCompoundE 多 seed 或 ND 负结果，才需要下载本版。

## 资产清单

| 文件 | 大小 | 内容 |
|---|---|---|
| `runs_full.tar.part00/01/02` | 1.77 + 1.77 + 0.93 GB | 合成 `runs_full.tar`（4.58 GB） |
| `runs_gap.tar` | 69 MB | 3 个 run：`teRDy_GDELT_public_seed2`、`tcompounde_GDELT_seed1/2` |
| `runs_upper.tar` | 351 MB | 两个大写目录 `TCompoundE_ICEWS14_seed0`、`TCompoundE_ICEWS05-15_seed0` |
| `nd_best.pkl.tar` | 850 MB | ND 路线唯一的权重 `r14000_s0_d1b_best.pkl` |
| `loose_files.tar` | 0.2 MB | 服务器工作目录根下的 ND 代码、训练日志、shell 脚本 |
| `early_pkg.tar.gz` | 10.6 KB | 2026-11-08 早期打包的 `README_SERVER.md` + `env/manifest.json`（含当时的 guard 数字），仅作历史留档 |
| `SHA256SUMS_extra.txt` | — | 以上全部文件的 sha256 |

GitHub 单个资产上限 2 GiB，所以 `runs_full.tar` 切成三片。合并：

```bash
cat runs_full.tar.part00 runs_full.tar.part01 runs_full.tar.part02 > runs_full.tar
sha256sum -c SHA256SUMS_extra.txt     # 只需其中 runs_full.tar 那一行
```

## `runs_full.tar` 内容（4.58 GB，80 个成员）

11 个此前未发布的 run 目录，每个含 `best.pt` + `config.json`，多数还带
`best.json` / `best_valid_ranks.npy` / `curve.jsonl` / `training_done.json`：

| run | best.pt | 用途 |
|---|---|---|
| `TeRDy_ICEWS14_seed2` | 382 MB | ICEWS14/TeRDy 第三个 seed |
| `TeRDy_ICEWS05-15_seed2` | 961 MB | ICEWS05-15/TeRDy 第三个 seed |
| `TeRDy_GDELT_seed2` | 44 MB | GDELT(D-clean)/TeRDy 第三个 seed |
| `TeRDy_ICEWS14_r14000_seed0/1/2` | 891 MB ×3 | rank 14000 容量对照三 seed |
| `tcompounde_ICEWS14_seed1/2` | 127 MB ×2 | TCompoundE 方差 |
| `tcompounde_ICEWS05-15_seed1/2` | 240 MB ×2 | TCompoundE 方差 |

另外打包了 `terdy_nd/`（ND 负结果实验代码 + `results/*.json` + 三个训练日志）
与服务器早期的 `results/`（5 个结果文件）。

## `runs_upper.tar` 为什么单独放

`TCompoundE_ICEWS14_seed0` / `TCompoundE_ICEWS05-15_seed0` 与对应的小写目录
`tcompounde_*` **键名相同但权重不同**（`embeddings.1.weight` 最大差 2.57 / 2.28），
训练时间也不同（11-09 11:30 vs 11-01 21:22）。它们不是重复目录，所以单独归档，
不要当成同一个 run。

## 从这些归档恢复实验

```bash
git clone <ANON_REPO_URL>.git && cd dsr-repro
gh release download v1.0 -R anonymous/dsr-repro -D _assets
gh release download v1.1-server-archive -R anonymous/dsr-repro -D _assets_extra
python scripts/verify_assets.py && python scripts/unpack_assets.py

# 追加的 run 直接解进 runs/
cat _assets_extra/runs_full.tar.part0* > /tmp/runs_full.tar
tar -xf /tmp/runs_full.tar -C /tmp && mv /tmp/knn_bundle/runs/* runs/
tar -xf _assets_extra/runs_gap.tar -C /tmp && mv /tmp/runs/* runs/
tar -xf _assets_extra/runs_upper.tar -C /tmp && mv /tmp/runs/TCompoundE_* runs/

python repro.py check
```

`config.json` 里的 `data` 已在 v1.0 的包里统一成 `data/<dataset>`，无需再改。

## 技术上不归档的内容（可重建）

| 内容 | 体积 | 重建方式 |
|---|---|---|
| 服务器 `rel/` 打包目录 | 3.0 GB | 就是 v1.0 的 15 个资产 |
| `knn_bundle/data/` | 583 MB | 就是 v1.0 的 4 个 `data_*` 包 |
| `knn_bundle/work/*.npz` | 3.3 GB | `dense_knn_gpu.py --stop_after_cache` 重扫 |
| `knn_bundle.zip` | 1.3 GB | 与仓库 `code/` + v1.0 数据重复 |
