# Backbone training (optional)

The six backbone checkpoints used by the retrieval experiments were trained with the
scripts in this directory. You do **not** need to retrain them: the released
checkpoints under `runs/<run>/best.pt` reproduce every number in the paper.

If you do want to retrain, the entry point is `train_clean.py`; it takes the dataset
directory, the model name (`TeRDy` or `TCompoundE`), the seed and the hyper-parameters
listed in `runs/<run>/config.json`. Hyperedges follow the original TeRDy/TCompoundE
settings — see `docs/paper_v11.md` §5.1 for the per-dataset table.

Notes that matter for reproducing the numbers:

* Selection is on VALID only (`valid_every 5`, `patience 10`, `min_delta 1e-4`),
  never on TEST.
* Ranks are produced with filtered evaluation over the full candidate set; TEST is
  scored exactly once per run.
* `sizes` in every config already accounts for the doubled relation table
  (`2R` rows: forward facts at `r < R`, inverse facts at `r >= R`). Getting this
  wrong silently halves the relation range.
