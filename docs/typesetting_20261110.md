# 附录 B 重构与 PDF 排版收尾（2026-11-10）

## 1. 为什么改

用户反馈“我让你补的 H@1 哪里去了”。核查：C-11 的 H@1/H@3/H@10 数据确实存在，但稿件的附录 B 里**同时躺着两张 H@k 表**
（一张 10 列 10 行，一张 6 列 20 行），编号还都叫 B.2/B.3，读者无法判断哪张是“补上的那张”；同时 15 张全宽表挤在
12–14 页的双栏文档里，LaTeX 把溢出的浮动体堆到末尾，出现“表在标题之后好几页”的孤儿表。

## 2. 做了什么

| 项 | 处理 |
|---|---|
| 重复 H@k 表 | 删掉 10 列旧表，20 行紧凑表提为 **表 B-2**，逐查询 rank dump 现算，含 H@1/H@3/H@10 的“骨干→+DR”位移 |
| 附录编号 | 表 B-1 打乱对照 / 表 B-2 H@k / 表 B-3 γ 敏感性 / 表 B-4 两套过滤表口径差，各 1 次，无重号 |
| 缺标题的表 | 补 **表 R-1**（§3.2 禁用数字）、**表 8**（残差 vs 概率插值）、**表 9**（实现对应）、**表 C-1**（缺口索引），caption*/table* = 15/15 |
| caption 丢失根因 | 转换器在遇到第一个非表格行时就把 `pending_tab` flush 成正文字体，凡“caption 与表体之间夹一段说明”的表全部丢 caption ⇒ 改为一直保留到表体 |
| caption 正则 | `([A-Z]?\d+(?:-\d+)?)` 匹配不了 `表 B-1` ⇒ `([A-Za-z]?-?\d+(?:-\d+)?)` |
| 列宽 | 单 X 列会塌（表 4 一度一字一行）；改为加权 X（`\hsize` 权重 ∝ 最长单元格长度^0.85，下限 7）；≥7 列改用等比缩放 |
| 浮动体 | `table*[!t]` + `dbltopnumber=4`、`dbltopfraction=0.95`、`textfraction=0.05`、`dblfloatpagefraction=0.75`；放弃 `\clearpage`（会多出 4 张近空白页）|
| 交叉引用 | 附录 C 的 C-01…C-16 逐条改成“见 表 B-3 / 表 B-4 / 表 B-2”式精确指向 |

尝试过但不可用：`cuted.sty`（`strip` 环境可就地排全宽表）——本机 MiKTeX 离线仓库无该包，
`mpm --install cuted` 与 `--install=sttools` 均返回 `The requested package is unknown`。

## 3. 现状

- `draft_v11/latex/dsr_v11.pdf`：**14 页**，xelatex 两遍 `rc=0`、`0` 个 `!` 错误、`0` 处 `Missing character`、无 >20pt Overfull。
- 表格位置：表 1 (p6)、表 3 (p7)、图 2 (p9)、表 B-1/B-2/B-3 (p12)、表 B-4 + 表 C-1 (p13–14)。
- `draft_v11/GCP_v11_模型稿_初稿.md`：491 行；备份 `GCP_v11_模型稿_初稿.md.bak_appB`。

## 4. 复现

```powershell
cd draft_v11/latex
python md2tex_dsr.py           # md -> dsr_v11.tex
xelatex dsr_v11.tex; xelatex dsr_v11.tex
```
