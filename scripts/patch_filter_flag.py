"""Add a leak-free filter-table option to every evaluating script.

Background (2026-11-11 audit): every script unconditionally read
`to_skip.pickle`, which is byte-identical to `test_filter.pickle` (TRAIN+VALID+TEST
answers).  VALID model selection therefore saw TEST answers.  The backbone is
unaffected (`train_clean.py` uses `validation_filter.pickle`), so only the
selection pass has to be redone.

This patch adds `tkg_knn.load_filter()` and a `--filter {auto,to_skip,
validation_filter,test_filter}` flag to each entry point.  `auto` (the new
default) resolves to `validation_filter.pickle` on the valid split and
`test_filter.pickle` on test, falling back to `to_skip.pickle` when the split
has no dedicated table (e.g. `data/GDELT_public`).

Run from anywhere:  python patch_filter_flag.py
"""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNN = ROOT / "code" / "knn"

# ---------------------------------------------------------------- tkg_knn ----
TK_ANCHOR = '''def infer_sizes(train: np.ndarray):'''

TK_HELPER = '''FILTER_CHOICES = ("auto", "to_skip", "validation_filter", "test_filter")


def load_filter(data_dir: Path, split: str, which: str = "auto"):
    """Load the filtered-evaluation table for `split`.

    Returns ``(table, name)`` where ``name`` is the pickle stem that was read.

    ``which="auto"`` picks the table that cannot leak across splits:
    ``validation_filter.pickle`` (TRAIN+VALID answers) on the valid split and
    ``test_filter.pickle`` (TRAIN+VALID+TEST) on test.  ``which="to_skip"``
    reproduces the pre-2026-11-11 behaviour, in which the valid split was also
    filtered with TEST answers (2.09% / 1.79% / 13.50% of VALID queries on
    ICEWS14 / ICEWS05-15 / GDELT had at least one extra answer removed).
    """
    if which == "auto":
        which = "validation_filter" if split == "valid" else "test_filter"
    path = data_dir / f"{which}.pickle"
    if not path.exists():
        fallback = data_dir / "to_skip.pickle"
        print(f"[filter] {path.name} not found; falling back to to_skip.pickle")
        path = fallback
    with path.open("rb") as fh:
        return pickle.load(fh), path.stem


'''

TK_REPL = (TK_ANCHOR, TK_HELPER + TK_ANCHOR)

# ------------------------------------------------------- script call sites ---
# (filename, old, new)
CALL_SITES = [
    (
        "cp_dr_lean.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "dr_only.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "cp_only.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "knn_only.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "bucket_ranks.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "residual_form.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "score_from_nb.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "cp_dr_stack.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        flt = pickle.load(fh)\n",
        "    flt, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
    (
        "dense_knn_gpu.py",
        '    with (args.data / "to_skip.pickle").open("rb") as fh:\n'
        "        filters = pickle.load(fh)\n",
        "    filters, flt_name = T.load_filter(args.data, args.split, args.filter)\n",
    ),
]

# protocol strings that must stop claiming `to_skip.pickle` unconditionally
PROTOCOL = [
    (
        "cp_dr_lean.py",
        '            "filter": "to_skip.pickle via tkg_knn.filtered_ranks, both directions",',
        '            "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",',
    ),
    (
        "cp_dr_stack.py",
        '            "filter": "to_skip.pickle via tkg_knn.filtered_ranks, both directions",',
        '            "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",',
    ),
    (
        "dr_only.py",
        '           "protocol": {"filter": "to_skip.pickle, both directions",',
        '           "protocol": {"filter": f"{flt_name}.pickle, both directions",',
    ),
    (
        "cp_only.py",
        '           "protocol": {"filter": "to_skip.pickle, both directions", "q_stride": args.q_stride,',
        '           "protocol": {"filter": f"{flt_name}.pickle, both directions", "q_stride": args.q_stride,',
    ),
]


def patch_argparse(text: str, fname: str) -> str:
    marker = 'ap.add_argument("--split", '
    idx = text.find(marker)
    if idx < 0:
        raise SystemExit(f"{fname}: --split argument not found")
    line_start = text.rfind("\n", 0, idx) + 1
    line_end = text.find("\n", line_start) + 1
    line = text[line_start:line_end]
    indent = line[: len(line) - len(line.lstrip())]
    added = (
        f'{indent}ap.add_argument("--filter", default="auto",\n'
        f'{indent}                choices=list(T.FILTER_CHOICES),\n'
        f'{indent}                help="filtered-eval table; auto = leak-free per split")\n'
    )
    return text[:line_end] + added + text[line_end:]


def main() -> None:
    tk = KNN / "tkg_knn.py"
    text = tk.read_text(encoding="utf-8")
    if "def load_filter(" in text:
        print("[skip] tkg_knn.load_filter already present")
    else:
        old, new = TK_REPL
        assert text.count(old) == 1, "tkg_knn anchor not unique"
        tk.write_text(text.replace(old, new), encoding="utf-8")
        print("[ok] tkg_knn.py: load_filter + FILTER_CHOICES")

    for fname, old, new in CALL_SITES:
        p = KNN / fname
        text = p.read_text(encoding="utf-8")
        if "T.load_filter(" in text:
            print(f"[skip] {fname}: call site already patched")
        else:
            assert text.count(old) == 1, f"{fname}: load block not unique ({text.count(old)})"
            text = text.replace(old, new)
            p.write_text(text, encoding="utf-8")
            print(f"[ok] {fname}: load_filter call")
        text = p.read_text(encoding="utf-8")
        if '"--filter"' in text:
            print(f"[skip] {fname}: --filter already declared")
        else:
            p.write_text(patch_argparse(text, fname), encoding="utf-8")
            print(f"[ok] {fname}: --filter flag")

    for fname, old, new in PROTOCOL:
        p = KNN / fname
        text = p.read_text(encoding="utf-8")
        if old not in text:
            print(f"[warn] {fname}: protocol string not found (already dynamic?)")
            continue
        assert text.count(old) == 1, f"{fname}: protocol string not unique"
        p.write_text(text.replace(old, new), encoding="utf-8")
        print(f"[ok] {fname}: protocol string uses flt_name")

    # timing_breakdown.py reads the table inline (no `flt` variable, no --split
    # argument beyond the shared one); keep it consistent with the others.
    tb = KNN / "timing_breakdown.py"
    text = tb.read_text(encoding="utf-8")
    old = '    flt = pickle.loads((args.data / "to_skip.pickle").read_bytes())'
    if old in text:
        new = '    flt, flt_name = T.load_filter(args.data, args.split, args.filter)'
        assert text.count(old) == 1
        text = text.replace(old, new)
        tb.write_text(text, encoding="utf-8")
        print("[ok] timing_breakdown.py: load_filter call")
        if '"--filter"' not in tb.read_text(encoding="utf-8"):
            tb.write_text(patch_argparse(tb.read_text(encoding="utf-8"), "timing_breakdown.py"),
                          encoding="utf-8")
            print("[ok] timing_breakdown.py: --filter flag")
    else:
        print("[skip] timing_breakdown.py: already patched or shape changed")


if __name__ == "__main__":
    main()
