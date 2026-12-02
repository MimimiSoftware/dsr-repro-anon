"""Normalize the files copied from the training server so the repo is self-contained
and leaks no host names.

1. `runs/*/config.json`: rewrite the two absolute fields (`data`, `out`) to repo-relative
   paths, and drop the `code_hashes` entries for files that are not shipped here
   (run_queue*.py / gate_*.py were queue helpers, not part of the released pipeline).
2. `code/backbone/README_RUNTIME.md`: replaced by a neutral note — the original
   recorded internal host names, ports and queue PIDs.

Idempotent: running it twice changes nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DROP_CODE_HASHES = {"run_queue.py", "run_queue_parallel.py", "gate_clean.py", "gate_original.py"}

NEUTRAL_RUNTIME = """# Backbone training (optional)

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
"""


def main() -> int:
    changed = 0

    for cfg_path in sorted((ROOT / "runs").glob("*/config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ds = cfg.get("dataset")
        # The two GDELT protocols are different splits and must never share a path.
        data_dir = "GDELT_public" if "GDELT_public" in cfg_path.parent.name else ds
        before = json.dumps(cfg, sort_keys=True)

        cfg["data"] = f"data/{data_dir}"
        cfg["out"] = "."
        cfg.pop("code_hashes", None)  # queue/helper hashes are not part of this release

        after = json.dumps(cfg, sort_keys=True)
        if after != before:
            cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            changed += 1
            print(f"[cfg] {cfg_path.relative_to(ROOT)}")

    rt = ROOT / "code" / "backbone" / "README_RUNTIME.md"
    if rt.exists() and rt.read_text(encoding="utf-8") != NEUTRAL_RUNTIME:
        rt.write_text(NEUTRAL_RUNTIME, encoding="utf-8")
        changed += 1
        print(f"[doc] {rt.relative_to(ROOT)}")

    print(f"normalized {changed} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
