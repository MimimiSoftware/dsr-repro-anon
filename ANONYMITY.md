# Anonymity notice

This repository is an anonymised copy prepared for double-blind review.

## What was removed or replaced

| Item | Treatment |
|---|---|
| GitHub account and repository slug in text | replaced by `<ANON_REPO_URL>` / `anonymous/dsr-repro` |
| `LICENSE` copyright holder | `Copyright (c) 2026 Anonymous Authors` |
| Old manuscript drafts (`docs/paper_*.pdf`, `docs/paper_v11.*`, `docs/latex/dsr_v11.pdf`) | deleted from this copy |
| LaTeX sources of those drafts (`docs/v5_src/`) | deleted from this copy (they carried a GitHub URL footnote) |
| Personal names inside docs and scripts | replaced by `Anonymous` |

## What is still here, on purpose

* `results/local/**` — every JSON and every per-query rank dump the paper cites.
  These are what make the tables recomputable without a GPU.
* `runs/**` — run metadata (hyperparameters, data/code hashes, best epoch,
  VALID ranks).  Weights are **not** here; they are attached as release assets.
* `docs/**` working notes — several are written in Chinese; they are kept as-is
  because they document the experiment history (including negative results).
  No personal identifiers remain in them.

## How to use the placeholder

`<ANON_REPO_URL>` stands for the anonymous artefact URL shown on the review page.
When a command needs a repository argument, pass that URL, e.g.

```bash
gh release download v1.4-tce-paper -R <ANON_REPO_URL> -D _assets
```

If the artefact hosting service blocks `gh`, download assets through its web UI:
the five files `p1_*` … `p5_*` plus the matching `SHA256SUMS_*.txt`.

## If something leaks

Please report it through the review system (private) rather than in a public
comment, so the copy can be regenerated before the discussion becomes visible.
