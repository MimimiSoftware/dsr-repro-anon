"""Strip a UTF-8 BOM from every released .py / .md / .json file.

Python tolerates a BOM in source files, but it breaks `ast.parse`, shebang handling
on some shells and naive diff/review tools, so the release ships clean files.
Idempotent.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".md", ".json", ".txt", ".sh"}


def main() -> int:
    changed = 0
    for p in sorted(ROOT.rglob("*")):
        if p.suffix.lower() not in SUFFIXES or not p.is_file():
            continue
        if "_assets" in p.parts:
            continue
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            p.write_bytes(raw[3:])
            changed += 1
            print(f"[bom] {p.relative_to(ROOT)}")
    print(f"stripped BOM from {changed} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
