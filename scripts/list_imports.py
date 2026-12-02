"""Collect the third-party imports used by the released scripts, so the README can
state the real dependency set instead of a guessed one."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STDLIB = set(sys.stdlib_module_names)
LOCAL = {"tkg_knn", "cp_dr_lean", "cache_scores", "collect", "common", "models",
         "prepare", "regularizers", "test_protocol", "train_clean"}


def main() -> int:
    seen: dict[str, list[str]] = {}
    for p in sorted((ROOT / "code").rglob("*.py")):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as exc:  # pragma: no cover
            print(f"[parse-fail] {p}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module]
            else:
                continue
            for m in mods:
                top = m.split(".")[0]
                if top in STDLIB or top in LOCAL:
                    continue
                seen.setdefault(top, []).append(str(p.relative_to(ROOT)))

    for mod in sorted(seen):
        users = seen[mod]
        print(f"{mod:14s} {len(users):2d} file(s)  e.g. {users[0]}")
    print(f"\n{len(seen)} third-party module(s): {', '.join(sorted(seen))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
