"""Rewrite absolute `run` / `ckpt` paths inside released result JSONs into
repo-relative ones, so the release contains no local filesystem paths.

Idempotent: files that already carry relative paths are left untouched.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# C:\...\GCP_Unified_Rerun_20261030\runs\TeRDy_ICEWS14_seed0  ->  runs/TeRDy_ICEWS14_seed0
RUN_RE = re.compile(r"(?:[A-Za-z]:)?[\\/][^\"']*?[\\/](runs|data)[\\/]([^\\/\"']+)[\\/]?$")


def relify(value: str) -> str:
    m = RUN_RE.search(value)
    return f"{m.group(1)}/{m.group(2)}" if m else value


def walk(node):
    if isinstance(node, dict):
        return {k: (relify(v) if k in ("run", "ckpt", "data", "runtime", "cache", "base", "nb")
                    and isinstance(v, str) else walk(v))
                for k, v in node.items()}
    if isinstance(node, list):
        return [walk(x) for x in node]
    return node


def main() -> int:
    changed = 0
    for p in sorted(RESULTS.rglob("*.json")):
        raw = p.read_text(encoding="utf-8")
        if not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:\\", raw):
            continue
        obj = walk(json.loads(raw))
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        changed += 1
        print(f"[path] {p.relative_to(ROOT)}")
    print(f"rewrote paths in {changed} json file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
