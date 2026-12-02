# 第三个骨干 TNTComplEx：12 个骨干 + 四格五臂 + 配对消融

> 目的：检验 DSR 的「双源融合 > 最佳单源」是不是只在 TCompoundE 一族成立。
> TNTComplEx 是 Lacroix et al. (ICLR 2020) 的时变张量分解，与 TeRDy / TCompoundE 的
> 时间参数化**不同**（`Re⟨u_i, v^t_j⊙t_l + v_j, conj(u_k)⟩`：关系嵌入被时间嵌入逐元素调制），
> 用它做第三个骨干可以区分「骨干精度」与「时间建模方式」。

## 一、骨干（12 个 run，ICEWS 3 seed、GDELT 1 seed）

| 变体 | rank | TEST MRR | 论文 | 相对论文 |
|---|---|---|---|---|
| ICEWS14 | 6000 | **0.619241 ± 0.000236**（3 seed） | 0.620 | −0.0008 |
| ICEWS05-15 | 8000 | **0.681392 ± 0.000421**（3 seed） | 0.670 | **+0.0114** |
| GDELT 公开 | 6000 | **0.476199**（seed0） | 0.349 | **+0.1272** |
| GDELT D-clean | 6000 | **0.313120**（seed0） | — | — |

保真性说明：论文的 TNTComplEx 数字是在很小的维度上报告的（ICEWS14 0.620）；本表用的是与另两个骨干
同档的 rank（6000/8000），因此 GDELT 上显著高于论文值属预期（公开划分只有 500 个实体）。
阶段 F 的容量探针（`results/local/tnt_probe/`）：rank 100 → 0.5350，rank 500 → 0.6067，
**rank 2000 → 0.6180**（落在预声明区间 [0.615,0.625]），rank 8000 → VALID 0.6255 @ep60。
⇒ 实现正确，rank 100 的偏差是容量限制。

判据：C1（ICEWS14 ≥0.60、ICEWS05-15 ≥0.65、GDELT 公开 ≥0.32）**全部通过**；C2（sd ≤0.005）**通过**。

## 二、五臂（TEST，`q_stride=1`，ICEWS 3 seed、GDELT seed0）

Δ₂ = DSR − 最佳单源（CP/DR/纯检索/骨干四者取最大）。

| 变体 | 骨干 | +CP | +DR | **DSR** | 纯检索 | **Δ₂** | 最佳单源 |
|---|---|---|---|---|---|---|---|
| ICEWS14 | 0.619241 | 0.620063 | 0.628397 | 0.628348 | 0.624979 | **−0.000049 ± 0.000440** | DR |
| ICEWS05-15 | 0.681394 | 0.684498 | 0.687082 | **0.687192** | 0.670493 | **+0.000111 ± 0.000137** | DR |
| GDELT 公开 | 0.476199 | 0.478272 | 0.564048 | 0.564061 | **0.566254** | **−0.002193** | 纯检索 |
| GDELT D-clean | 0.313120 | 0.315953 | 0.416311 | 0.416311 | **0.418439** | **−0.002128** | 纯检索 |

逐 seed（ICEWS14）：Δ₂ = 0.000000 / −0.000511 / +0.000364，**正负交替、量级与 seed 噪声同阶**；
ICEWS05-15：+0.000257 / +0.000092 / −0.000016，同样是噪声级。

打乱值对照（DSR 位置打乱 key→value 后）：0.10 / 0.17 / 0.028 / 0.026 ⇒ 远低于骨干，融合不是分数平滑。

## 三、配对消融③（固定 K/τ/γ_DR，只把 γ_CP 归零；TEST）

| 变体 | γ_CP 选中值 | Δ₃（TNTComplEx） | Δ₃（TCompoundE 作者超参，对照） |
|---|---|---|---|
| ICEWS14 | 0.02 / 0.02 / 0.005（s0 为 **0.0**） | **−0.000049 ± 0.000440** | +0.000641 |
| ICEWS05-15 | 0.02 / 0.02 / 0.02 | **+0.000584 ± 0.000842** | +0.004491 |
| GDELT 公开 | 0.02 | **+0.000013** | +0.008079 |
| GDELT D-clean | **0.0** | **0.000000** | +0.012897 |

⇒ **CP 通道在 TNTComplEx 上完全失效**：两格里 VALID-1 直接把 γ_CP 选成 0，另外两格的配对消融也只有
1e-5 量级。而同一套 CP 先验在 TCompoundE 上有 +0.0006 ~ +0.0129 的稳定贡献。

## 四、跨骨干对照（这是本节的核心）

ICEWS14 上按 Δ₂ 排：

| 骨干 | 骨干 MRR | Δ₂ | 备注 |
|---|---|---|---|
| TeRDy | 0.6466 | +0.00077 | 时间嵌入 + 关系分解 |
| TCompoundE（作者超参） | 0.6433 | +0.00045 | 双曲/复数复合算子 |
| TCompoundE（rank 4000） | 0.6353 | +0.00222 | 同族，中等容量 |
| TCompoundE（旧 preset） | 0.6282 | +0.00273 | 同族，最小容量 |
| **TNTComplEx** | **0.6192** | **−0.00005** | 关系嵌入被时间逐元素调制 |

⇒ **Δ₂ 不随骨干精度单调变化**：最弱的 TNTComplEx 反而没有增益。真正决定增益的是
**骨干的时间建模方式是否与 CP 先验互补**：

- CP 先验本质是「按时间距离衰减的历史实体频率 + 关系加成」；
- TNTComplEx 的时间项 `v^t ⊙ t_l` 已经把「关系 × 时间」乘性耦合进打分，CP 提供的是同一类信号 ⇒ 冗余；
- TCompoundE / TeRDy 的时间项与关系嵌入是加性/分解式的，CP 能补上它们缺的那一部分。

因此「弱骨干 ⇒ 增益大」这条经验规律只在**同一族内**（TCompoundE 的 rank 2000→4000→6000）成立；
跨架构时决定因素是互补性，不是精度。

## 五、论文口径建议

1. 主表**保持六行**（两个骨干 × 三数据集），不把 TNT 塞进主表——它是机制检验，不是性能主张。
2. 新增一小节「第三个骨干：增益依赖时间建模的互补性」，报 4 格五臂 + Δ₃，并给出上表的跨骨干排序。
3. 结论从「六组合一致为正」改为：「在 TCompoundE / TeRDy 上为正（4/6 超出种子噪声带），
   在时间建模与 CP 同构的 TNTComplEx 上增益消失」——这是**适用边界**，不是否定。
4. 与「骨干越强增益越小」并列时要说清：那是同族内的容量效应（+0.0027 → +0.0004），
   与跨架构的互补性效应是两个不同的轴。

## 六、复现

```bash
# 骨干（12 个 run）
LIST="ICEWS14 ICEWS05-15 GDELT_PUB GDELT_DCLEAN" SEEDS="0 1 2" bash scripts/_tnt_hp.sh
# 五臂
VARIANTS="TNT_ICEWS14 TNT_ICEWS05-15" SEEDS="0 1 2" bash scripts/_remote_five_arms.sh
VARIANTS="TNT_GDELT_DCLEAN TNT_GDELT_PUB" SEEDS="0" bash scripts/_remote_five_arms.sh
# 配对消融③
bash _iso_test_tnt.sh TNT_ICEWS14 "0 1 2"
# 汇总
python3 scripts/_six_rows.py
```

产物：`results/local/paper_tnt/*.json`（骨干评测）、`results/local/tce_paper/TNT_*.json`（五臂 + rank dump）、
`results/local/tce_paper/iso_TNT_*.json`（配对消融）、`results/local/tce_paper/six_rows_summary.json`（九行汇总）。

## 七、复现材料的位置（第三方怎么拿到）

| 需要什么 | 在哪 |
|---|---|
| 代码（TNTComplEx 实现、build_backbone、五臂、消融脚本） | 本仓库 `code/backbone/models.py`、`code/knn/`、`scripts/` |
| **12 个检查点**（4.0 GB，best.pt + config + best.json + curve + VALID ranks） | Release **`v1.5-tnt`**，拆成 5 个 <2 GiB 资产 + `SHA256SUMS_tnt.txt` |
| 逐查询 filtered rank dump（8 个，12 MB） | 本仓库 `results/local/tce_paper/TNT_*_test_ranks.npz` |
| 五臂 / 消融的结果 JSON | 本仓库 `results/local/tce_paper/TNT_*.json`、`iso_TNT_*.json` |
| 骨干评测 JSON、容量探针 | `results/local/paper_tnt/`、`results/local/tnt_probe/` |
| run 元数据（超参、data/code hash、torch 版本、最佳 epoch） | 本仓库 `runs/tntcomplex_*/` |
| 总表（九行） | `results/local/tce_paper/six_rows_summary.json` |

**不重训的复现路径**（~10 min）：下载 `v1.5-tnt` 的 5 个资产 → `tar xzf` 得到 `runs/` →
`python3 scripts/_six_rows.py` 直接从仓库里的 rank dump 重算全部五臂数字（纯 CPU，无需 GPU）；
要看 H@k / 分桶 / bootstrap 也从同一批 dump 算。

**重训的复现路径**（~2 h GPU/seed）：`LIST=... SEEDS=... bash scripts/_tnt_hp.sh`（`--hp-profile`
与 rank 已按数据集写死），再 `scripts/_remote_five_arms.sh`。

Release 是 private 仓库，`releases/download/...` 直链会 404，必须用 `gh release download v1.5-tnt -R
anonymous/dsr-repro`，或 `api.github.com/repos/.../releases/assets/<id>` + `Accept: application/octet-stream`。