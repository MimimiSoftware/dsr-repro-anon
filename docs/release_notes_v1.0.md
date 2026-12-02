## DSR 复现资产（v1.0）

15 个 tar.gz + `SHA256SUMS.txt`，合计 3.2 GB。解包后得到论文表 1 / 表 3 所需的全部数据划分与冻结 checkpoint。

仓库是 **private**，`github.com/.../releases/download/...` 这类直链对未登录的 curl 会返回 404，
请用下面任一方式下载：

```bash
# 方式 A（推荐）
gh release download v1.0 -R anonymous/dsr-repro -D _assets

# 方式 B：走 API（需要一个有 repo 权限的 token）
TOKEN=$(gh auth token)
python scripts/verify_release_download.py        # 按方式 B 全量下载并逐字节校验

# 校验并解包
python scripts/unpack_assets.py
python repro.py check      # 期望 15 个 pickle 全 ok
```

`SHA256SUMS.txt` 可在此页单独下载，也可从仓库的 `_assets/SHA256SUMS.txt` 取（内容相同）。

### 数据划分（`data_*`）

| 资产 | 大小 | 说明 |
|---|---:|---|
| `data_ICEWS14.tar.gz` | 4.2 MB | train 72,826 / valid 8,941 / test 8,963 |
| `data_ICEWS05-15.tar.gz` | 22.6 MB | train 368,962 / valid 46,275 / test 46,092 |
| `data_GDELT_public.tar.gz` | 59.4 MB | 公开 split（文献口径，含 `probas.pickle`） |
| `data_GDELT_dclean.tar.gz` | 82.9 MB | D-clean 事实互斥 split，test 252,359 |

两个 GDELT split 不可混用：公开 split 的 test 有 25.36% 逐字出现在 train 里。

### 冻结 checkpoint（`ckpt_*`）

| 资产 | 大小 | 内含 |
|---|---:|---|
| `ckpt_TeRDy_ICEWS14_s0/s1.tar.gz` | 358.6 MB ×2 | `runs/TeRDy_ICEWS14_seed{0,1}/` |
| `ckpt_TeRDy_ICEWS05-15_s0/s1.tar.gz` | 894.6 MB ×2 | `runs/TeRDy_ICEWS05-15_seed{0,1}/` |
| `ckpt_TeRDy_GDELTdclean_s0/s1.tar.gz` | 41.5 MB ×2 | `runs/TeRDy_GDELT_seed{0,1}/` |
| `ckpt_TeRDy_GDELTpub_s0/s1.tar.gz` | 40.8 MB ×2 | `runs/teRDy_GDELT_public_seed{0,1}/` |
| `ckpt_TCE_ICEWS14_s0.tar.gz` | 119.8 MB | `runs/tcompounde_ICEWS14_seed0/` |
| `ckpt_TCE_ICEWS05-15_s0.tar.gz` | 225.3 MB | `runs/tcompounde_ICEWS05-15_seed0/` |
| `ckpt_TCE_GDELTdclean_s0.tar.gz` | 14.3 MB | `runs/tcompounde_GDELT_seed0/` |

每个目录含 `best.pt` + `config.json`（训练超参、`data_hashes`、原生环境）。
公开 split 的 TCompoundE 骨干未训练，无 checkpoint —— 这是已知的唯一资产缺口，
表 1 的 TCompoundE 两格因此只用 D-clean 口径。

### 可复现的数字（seed0，TEST，双向 filtered MRR）

| 组合 | Backbone | +CP+DR |
|---|---:|---:|
| ICEWS14 / TeRDy | 0.6466 | **0.6511** |
| ICEWS14 / TCompoundE | 0.6282 | **0.6456** |
| ICEWS05-15 / TeRDy | 0.6979 | **0.7038** |
| ICEWS05-15 / TCompoundE | 0.6586 | **0.6944** |
| GDELT(D-clean) / TeRDy | 0.3276 | **0.4071** |
| GDELT(D-clean) / TCompoundE | 0.2168 | **0.4069** |

单组合验证（ICEWS14 / TeRDy）实测 `base 0.6465536 → fused 0.6511309`，
骨干与记录的差为 6.78e-10。
