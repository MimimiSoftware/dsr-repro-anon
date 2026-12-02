# 2026-11-12 修订记录：干净选参重跑与全量核实

本轮针对审稿意见中最影响实验有效性的两项——验证选参读到了含 TEST 答案的过滤表、以及 TCompoundE 全量行缺少可对应的完成产物——重跑了受影响的评估，并把结果回填进稿件。

- 新稿：`docs/paper_20261112.tex` / `docs/paper_20261112.pdf`（14 页）
- 上一稿：`docs/paper_v11.md` / `docs/paper_v11.pdf`（保留不动）

## 1. 问题一：验证选参的过滤表

### 事实

评测与选参脚本原先统一读取 `to_skip.pickle`。该表由 TRAIN + VALID + TEST 共同构造，
因此在 VALID 阶段，候选实体会被 TEST 答案提前过滤掉，排名被低估。

三个数据集的过滤表可以直接对比（`data/<ds>/`）：

| 数据集 | `to_skip.pickle` | `validation_filter.pickle` | 是否相等 |
|---|---|---|---|
| ICEWS14 | 2,617,644 B | 2,375,926 B | 否 |
| ICEWS05-15 | 14,071,406 B | 12,746,311 B | 否 |
| GDELT (D-clean) | 43,975,671 B | 41,181,917 B | 否 |

`to_skip.pickle` 与 `test_filter.pickle` 逐字节等价；`validation_filter.pickle` 不含任何 TEST 事实。
生成关系见 `code/backbone/prepare.py`：`validation_filter = TRAIN + VALID`，`test_filter = TRAIN + VALID + TEST`。

### 影响面（`results/local/filter_impact.json`）

`code/knn/filter_impact.py` 对同一批 VALID 查询分别用两张表算排名，统计有多少方向被
TEST 答案改变：

| 数据集 | 受影响验证方向 | 比例 | 额外答案（对） |
|---|---:|---:|---:|
| ICEWS14 | 530 / 17,882 | 2.96% | 575 |
| ICEWS05-15 | 2,128 / 92,550 | 2.30% | 2,274 |
| GDELT (D-clean) | 112,477 / 494,544 | 22.74% | 150,954 |

TEST 侧 `changed_directions = 0`（TEST 本来就该用 `test_filter`），所以问题只影响选点，不影响读数的定义。

### 修法

`code/knn/tkg_knn.py` 新增：

```python
FILTER_CHOICES = ("auto", "to_skip", "validation_filter", "test_filter")

def load_filter(data_dir, split, which="auto"):
    if which == "auto":
        which = "validation_filter" if split == "valid" else "test_filter"
    path = data_dir / f"{which}.pickle"
    if not path.exists():
        print(f"[filter] {path.name} not found; falling back to to_skip.pickle")
        path = data_dir / "to_skip.pickle"
    ...
```

九个评测脚本（`dense_knn_gpu` / `cp_dr_lean` / `cp_dr_stack` / `dr_only` / `cp_only` /
`knn_only` / `bucket_ranks` / `timing_breakdown` / `residual_form`）都改为调用它，
并暴露 `--filter`（默认 `auto`）。四个脚本的 `protocol` 字段记录实际使用的表名。

训练侧不受影响：`code/backbone/train_clean.py` 自始使用 `validation_filter.pickle`
作为早停依据，因此骨干无需重训。

### 重选结果（`results/local/pick_compare.json`）

六组合、四个臂（CP / DR / 双源 / 纯检索）：

- `moved 6 / unchanged 0 / missing 0`
- 四个 ICEWS 组合：`cp`、`dr`、`both` 的配置都变，验证集选定的最佳单源仍是 `dr`
- 两个 GDELT 组合：四个臂全部变，且最佳单源由 `dr` 变为 `pure retrieval`

注意：这次比较同时改动了过滤表与候选网格（早期联合网格 → 现在四臂独立网格），
差异**不能单独归因于过滤表**。稿件附录已如实写明这一点。

### 并列规则可重放（`results/local/repick.json`）

`code/knn/repick.py` 用固定规则重放选点：验证 MRR 最高优先，并列取系数和较小者，
再按 `k` 升序、`tau` 升序。结果：24 个待选臂全部不变（`arms_checked 24 / changed 0`）。
说明新表里的 `picks` 不是靠浮点噪声决定的。

## 2. 六个组合的五臂主表（TEST，双向 filtered MRR）

由 `code/knn/clean_report.py` 从 `results/local/clean/` 现算，产物
`results/local/clean_report.json`、`clean_report_table.md`、`clean_report_paired.md`。

| 组合 | n | Backbone | +CP | +DR | 双源 | 纯检索 | Δ(双源−验证最佳单源) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ICEWS14 / TeRDy | 17,926 | 0.6466 | 0.6470 | 0.6503 | **0.6511** | 0.6282 | +0.000765 |
| ICEWS14 / TCompoundE | 17,926 | 0.6282 | 0.6341 | 0.6429 | **0.6456** | 0.6395 | +0.002732 |
| ICEWS05-15 / TeRDy | 92,184 | 0.6979 | 0.7010 | 0.7021 | **0.7038** | 0.6618 | +0.001673 |
| ICEWS05-15 / TCompoundE | 92,184 | 0.6586 | 0.6761 | 0.6853 | **0.6944** | 0.6829 | +0.009030 |
| GDELT (D-clean) / TeRDy | 31,546 | 0.3276 | 0.3440 | 0.3964 | **0.4073** | 0.3990 | +0.008327 |
| GDELT (D-clean) / TCompoundE | 31,546 | 0.2168 | 0.2242 | 0.3995 | **0.4043** | 0.4029 | +0.001384 |

与旧表（`to_skip` 选参）相比：四个 ICEWS 组合的双源值完全不变；GDELT/TeRDy 由 0.4071
变为 0.4073；**GDELT/TCompoundE 由 0.4069 变为 0.4043**，并且它与纯检索的配对区间跨零。

## 3. 配对区间（同一导出，按事实身份连接）

`code/knn/paired_stats.py` 按 `(fact_id, direction)` 做一对一连接，不按位置。
三例严格检查（`--strict`）全部通过：无重复键、无非单调键、`positional_order_identical=True`、
`target_agree_ratio=1.0`。bootstrap 5,000 次，随机种子 20261111，同一事实正反向先取孪生平均。

| 组合 | 双源减 | Δ MRR | 95% CI | 改善/退化/不变 |
|---|---|---|---:|---|
| ICEWS14 / TeRDy | DR | +0.000765 | [+0.000008, +0.001507] | 1,212 / 1,488 / 15,226 |
| ICEWS14 / TCompoundE | DR | +0.002732 | [+0.001693, +0.003780] | 1,129 / 993 / 15,804 |
| ICEWS05-15 / TeRDy | DR | +0.001673 | [+0.001068, +0.002256] | 6,471 / 6,392 / 79,321 |
| ICEWS05-15 / TCompoundE | DR | +0.009030 | [+0.008234, +0.009796] | 10,000 / 9,637 / 72,547 |
| GDELT (D-clean) / TeRDy | 纯检索 | +0.008327 | [+0.006690, +0.009989] | 8,463 / 11,125 / 11,958 |
| GDELT (D-clean) / TCompoundE | 纯检索 | +0.001384 | [−0.000137, +0.002895] | 7,412 / 11,023 / 13,111 |

上一稿中「跨文件未核序」的两行（ICEWS14/TCompoundE、GDELT/TCompoundE）现在都能配对，
`tab:alignedci` 不再有缺项。

## 4. 问题二：TCompoundE D-clean 全量行

锁定配置 `K=256, tau=0.1, g_CP=2, g_DR=12`（与主表该行联合系数一致）在 GDELT D-clean
全量 TEST 上重跑：

- `results/local/clean/GDELT_dclean_TCE_locked_test.json`：`n_q = 504,718`
- 骨干 0.216996、双源 0.408675、纯检索 0.406143、双源−骨干 +0.191678、双源−纯检索 +0.002532

稿件旧值 0.408670 / 0.406124 / +0.191673 / +0.002546 与新值只差末几位（≤5e-6，
四舍五入）。结论：该行本来就是这个配置的产物，只是此前没有留下完成记录；
现在补齐了产物，并保留「点估计为正、子样本区间跨零」的限定。

TeRDy 行沿用已归档的 `K=512, tau=0.1, g_CP=20, g_DR=40` 结果（0.412934 / 0.402184）。

## 5. GDELT 三 seed（Stage D）

两骨干各三个种子，CP / DR / 纯检索 / 双源都在**各自的干净 VALID** 上独立选点
（`--configs 128:0.1,256:0.1,512:0.1`），六个种子的最佳单源全部是纯检索。

| 骨干 | seed | 骨干 | CP | DR | 纯检索 | 双源 | Δ单源 | Δ骨干 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TeRDy | 0 | 0.3276 | 0.3440 | 0.3964 | 0.3990 | **0.4073** | +0.008327 | +0.079696 |
| TeRDy | 1 | 0.3252 | 0.3425 | 0.3973 | 0.3991 | **0.4081** | +0.008957 | +0.082900 |
| TeRDy | 2 | 0.3297 | 0.3474 | 0.3973 | 0.3991 | **0.4085** | +0.009400 | +0.078760 |
| TCompoundE | 0 | 0.2168 | 0.2242 | 0.3995 | 0.4029 | **0.4043** | +0.001384 | +0.187516 |
| TCompoundE | 1 | 0.2148 | 0.2244 | 0.3996 | 0.4041 | **0.4057** | +0.001597 | +0.190882 |
| TCompoundE | 2 | 0.2144 | 0.2249 | 0.3980 | 0.4031 | **0.4053** | +0.002257 | +0.190951 |

聚合：TeRDy 双源 0.407935 ± 0.000587、Δ单源 +0.008895 ± 0.000539；
TCompoundE 双源 0.405101 ± 0.000737、Δ单源 +0.001746 ± 0.000455。
TCompoundE seed0 的区间跨零（[−0.000057, +0.002895]），另外五个全正。

## 6. 稿件改了哪些地方

`scripts/patch_paper.py` 从上一稿重新生成新稿（每次从源稿重来，不在已改文件上叠加）。
所有替换都用「锚点必须唯一命中，否则中止」，没有正则、没有 HTML 实体。

| 位置 | 改动 |
|---|---|
| `tab:clean` | 六行五臂换成干净选参结果；末列改为「双源减验证集选定单源」 |
| `tab:alignedci` | 六行全部标「已对齐」，删除"跨文件未核序""缺对应排名" |
| `tab:rankchanges` | 六行改善/退化/不变改用同一导出的事实级配对 |
| `tab:seedarms` | GDELT 六 seed 换成独立选点结果；表注改为「各自 seed 的干净验证集」 |
| `tab:dcleanfull` | 两行换成核实/重跑值；段内说明相应改写 |
| 附录「实际过滤与并列规则」 | 整段重写：按划分选表、`--filter` 语义、影响比例、并列规则、`repick` 证据 |
| §「最终配置的配对统计」 | 整段重写：同一导出、事实身份连接、目标一致率 1 |
| §「三种子五臂记录」 | 重写：独立选点 + 六个逐 seed 区间 |
| 结论 / 限制 | 按新结果重写：五个组合区间为正、唯一跨零为 GDELT/TCompoundE；ICEWS 种子方差未测 |
| 交叉引用 | 三处"D-clean 行待核实""复现包未含缓存""检索选参读取含 TEST 答案"改写 |

改后全文对冲措辞检查：`未核实` / `待核实` / `缺对应` / `跨文件未核序` / `反推` /
`边际臂` / `有限网格` / `未在本地归档` / `尚未完整对齐` 均为 0 次；
`0.408670` / `0.406124` 等旧值 0 次。仅 `留空` 保留 2 处，都是「不再有留空单元」的正面表述。

编译：`xelatex` 两遍，`rc=0`、`!` 错误 0、`Missing character` 0、Overfull > 20pt 0，共 14 页。

## 7. 逐项回应审稿意见

| 意见 | 本轮处置 | 状态 |
|---|---|---|
| P0-1 验证选参读含 TEST 答案的过滤表 | 加 `load_filter`/`--filter`，VALID 改读干净表并全部重选；量化影响；`repick` 证明并列规则稳定 | 已闭合 |
| P0-2 五臂排名需可按事实身份对应 | 新增 `clean_eval.py --dump_ranks`，导出 `fact_id`/`direction`/`target`/配置/检查点；`paired_stats.py` 严格连接 | 已闭合 |
| P0-3 TCompoundE D-clean 全量待核实 | 按锁定配置重跑全量，数字与旧值差 ≤5e-6 | 已闭合 |
| P0-4 GDELT 各 seed 独立选单源 | Stage D 三 seed × 两骨干，四臂各自在干净 VALID 选点 | 已闭合 |
| P1 重新生成区间与改善/退化计数 | 六行配对区间 + 六行名次变化，全部来自同一导出 | 已闭合 |
| P1 替换反推值、收紧摘要与结论 | GDELT seed1/2 骨干改为直接导出；结论/限制重写 | 已闭合 |
| 表 14 与表 13 自相矛盾 | 两表现在同源同连接；表 13 已无缺项 | 已闭合 |

仍开放（已在稿件「限制」中写明，不能靠本轮实验解决）：

1. ICEWS14 与 ICEWS05-15 只有 seed0，种子方差未测；
2. 覆盖分桶仍用最近邻代理，不是真实历史条数；
3. GDELT 的 DR 残差系数顶在搜索网格上界，无法判断更大系数是否更好，
   因此该组合只能写"检索接管排序"，不能写"两类证据互补"。
