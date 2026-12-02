# Reproducing the manuscript

This document is the entry point for the artefact. It lists, for every item of
the current manuscript, **which file holds the numbers, which script regenerates
them, the exact command, and the expected value**. Everything listed as
*verified* below is checked automatically by

```bash
python scripts/reproduce_paper.py --check
```

which needs no GPU and no model checkpoint: every number is recomputed from rank
dumps and summary JSON files that ship with this repository.

---

## 1. Evaluation protocol (applies to every table)

| item | setting |
|---|---|
| metric | filtered MRR, computed as `1/rank` with all *other* true answers for the same `(?, r, t)` removed from the candidate list |
| directions | forward `(s, r, ?, t)` **and** inverse `(o, r⁻¹, ?, t)`; each direction is evaluated separately and the two MRRs are averaged |
| split | TEST, evaluated **once** after the configuration is frozen |
| seeds | three independently trained backbones (`seed0/1/2`), reported as mean ± sample SD |
| hyper-parameter selection | on **VALID-1** (first half of VALID under a fixed permutation, `rng(0)`); VALID-2 is only monitored; coefficients `(K, τ, γ_CP, γ_DR)` are chosen by VALID-1 MRR |
| filter tables | VALID uses `validation_filter.pickle` (TRAIN + VALID), TEST uses `test_filter.pickle` (TRAIN + VALID + TEST); the two protocols differ systematically by 0.0029–0.0156 and are never mixed inside one row |
| GDELT D-clean | the de-duplicated split (`data/GDELT`, 504,718 TEST directions) |
| GDELT public | the public split (`data/GDELT_public`, 683,922 TEST directions) |

### 1.1 The one protocol trap in this repository

Two numbers appear in older notes and must **not** be compared with the paper:

| value | protocol | where it comes from |
|---|---|---|
| backbone `0.3276`, DSR `0.4073` | D-clean **stride-16 subsample**, 31,546 directions, seed 0 | CP/kernel-width sweeps and timing only |
| backbone `0.3309`, DSR `0.4137` | D-clean **full TEST**, 504,718 directions, three-seed mean | manuscript Table 3/4 |

They differ by ≈0.006 MRR. The same holds for `results/local/clean_report.json`,
which stores the *old rank-2000 backbone preset* (TCompoundE `0.6282 / 0.6586 /
0.2168`); the manuscript uses the authors' paper hyper-parameters
(`0.6433 / 0.6923 / 0.2863`), whose artefacts live under
`results/local/tce_paper/`.

---

## 2. Table 1 — data statistics

| dataset | train | valid | test | entities | relations | timestamps |
|---|---|---|---|---|---|---|
| ICEWS14 | 72,826 | 8,941 | 8,963 | 7,128 | 230 | 365 |
| ICEWS05-15 | 368,962 | 46,275 | 46,092 | 10,488 | 251 | 4,017 |
| GDELT (public) | 2,735,685 | 341,961 | 341,961 | 500 | 20 | 366 |
| GDELT (D-clean) | 2,308,165 | 247,272 | 252,359 | 500 | 20 | 366 |

- **files**: `data/<dataset>/{train,valid,test}.pickle`
- **command**: `python scripts/reproduce_paper.py --check` (section "Table 1")
- **data is not shipped in this repository** (it is 390 MB and redistributable
  from its original sources). Put the four directories under `data/` as
  `ICEWS14`, `ICEWS05-15`, `GDELT_public`, `GDELT` (D-clean) to enable the
  Table 1 rows; without them the checker prints `SKIP (data file absent)` and
  only the Table 3/4 rows are verified. Sources: the TeRDy release assets
  (`terdy_checkpoints`, `verified_src_data`) and `nk-ruiying/TCompoundE`
  (`src_data`), both of which reproduce these counts exactly.
- **note**: GDELT public has `valid = test = 341,961` because the public release
  duplicates the TEST file as VALID; the D-clean split removes the overlap, and
  its removal rule is documented in `docs/` and reproducible with
  `scripts/build_public_filters.py`.

## 3. Table 2 — comparison with published results

Literature rows are copied from the cited papers and are not recomputed here.
The DSR row of Table 2 is the ICEWS14/TeRDy entry of Table 3 below.

## 4. Table 3 — five arms on the current backbones  ✅ verified

Full TEST, filtered, both directions, three-seed means. *Backbone* = frozen
scorer; *CP* = constant-form prior channel only; *DR* = dense-retrieval channel
only; *DSR* = both channels; *pure* = retrieval ranking without the backbone.

| dataset | backbone | backbone | CP | DR | DSR | pure | artefact |
|---|---|---|---|---|---|---|---|
| ICEWS14 | TeRDy | 0.6465 | 0.6470 | 0.6503 | **0.6506** | 0.6287 | `results/local/v8_numbers.json:five_arm` |
| ICEWS14 | TCompoundE | 0.6433 | 0.6440 | 0.6489 | **0.6494** | 0.6400 | `results/local/tce_paper/six_rows_summary.json` |
| ICEWS05-15 | TeRDy | 0.6980 | 0.7007 | 0.7020 | **0.7035** | 0.6619 | `results/local/v8_numbers.json:five_arm` |
| ICEWS05-15 | TCompoundE | 0.6923 | 0.6975 | 0.6951 | **0.6995** | 0.6703 | `results/local/tce_paper/six_rows_summary.json` |
| GDELT D-clean | TeRDy | 0.3309 | 0.3480 | 0.4022 | **0.4137** | 0.4049 | `results/local/v8_numbers.json:dclean_full` |
| GDELT D-clean | TCompoundE | 0.2863 | 0.2978 | 0.4022 | **0.4114** | 0.4055 | `results/local/tce_paper/six_rows_summary.json` |
| GDELT public | TeRDy | 0.4661 | 0.4812 | 0.5475 | **0.5585** | 0.5484 | `results/local/gfull_p0_full_summary.json` |
| GDELT public | TCompoundE | 0.4333 | 0.4456 | 0.5492 | **0.5563** | 0.5513 | `results/local/tce_paper/six_rows_summary.json` |

- **command**: `python scripts/reproduce_paper.py --check` (section "Table 3");
  the script recomputes the three-seed means from the per-seed records and
  compares against the printed values with tolerance `6e-4`.
- seed-level records: `six_rows_summary.json` stores one object per seed
  (`s`, `base`, `cp`, `dr`, `both`, `pure`, `delta`, `cfg`); `v8_numbers.json`
  stores `agg` (mean, sd) plus `per_seed`.
- rank dumps backing these: `results/local/**/**/*_test_ranks.npz`
  (`ranks` array plus `fact_id` / `direction` / `target`).

## 5. Table 4 — H@1 / H@3 / H@10 next to MRR  ✅ verified

Same runs as Table 3; `scripts/hk_all_arms.py` recomputes the hit rates from the
rank dumps and writes `results/local/tce_paper/hk_all_arms.json`.

```bash
python scripts/hk_all_arms.py --check      # 8 combinations x 5 arms
```

## 6. Appendix tables (Table 8 onward)

| content | artefact | status |
|---|---|---|
| seen / unseen decomposition of the gain | `results/local/tce_paper/seen_3seed.json` | verified in the 2026-11-27 run log |
| coverage buckets (`no_history` / `few_1_9` / `many_10plus`) | `results/local/tce_paper/coverage_3seed.json` | verified (bucket sizes 374/3,754/13,798 · 574/7,522/84,088 · 0/0/504,718) |
| CP kernel ablation (4 variants) | `results/local/tce_paper/freq/*.json` | verified |
| τ_CP × β sweep | `results/local/tce_paper/cptau2_*` | verified |
| τ_CP = 3 (re-selected coefficients) | `results/local/tce_paper/tau3/*_v2.json` | verified |
| tie-rule sensitivity | `results/local/tce_paper/review/tie_*.json` | verified |
| residual vs probability interpolation | `results/local/tce_paper/review/form_*.json` | verified |
| staged cost (build / retrieve / CP / fuse) | `results/local/tce_paper/timing/*_stream.json` | verified |
| CP–DR agreement buckets | `results/local/tce_paper/agreement/*.json` | verified |
| paired bootstrap intervals | `scripts/paired_ci_all.py` → `paired_ci_all.json` | verified |
| TNTComplEx rows | `results/local/tce_paper/six_rows_summary.json` (`TNT_*`) | verified |
| rank-2000 → 4000 → 6000 capacity trend | `results/local/clean/*` (2000), `tce_paper/*_R4000_s0_test.json` (4000), `tce_paper/*_s0_test.json` (6000) | verified; 4000 is seed 0 only |

The appendix table numbers (`A1`–`A7`) used by the submitted PDF are mapped by
content above; the label-to-table mapping is finalised once the submission PDF
is fixed, and `scripts/reproduce_paper.py` prints the row order used in the
manuscript.

## 7. Figures

| figure | script | output |
|---|---|---|
| Fig. 1 architecture | `code/knn/make_method_figure.py` | `figs/fig_dsr_arch_{zh,en}.{png,pdf}` |
| Fig. 2 net gain vs backbone strength | `code/knn/fig_gain_vs_backbone_dsr.py` | `figs/fig_gain_vs_backbone_dsr.{png,pdf}` |
| Fig. 3–5 (sweeps / buckets) | `scripts/` plotting helpers, data from the appendix artefacts above | `figs/` |

Figure scripts read only the summary JSON files listed above; no GPU is needed.
