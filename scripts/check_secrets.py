"""Release-time hygiene scan: make sure no credential, internal host name or
absolute path from a private cluster leaked into the repository.

Run before every push; exit code 1 means the release must be blocked.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = [
    (r"ge9FB48", "gpushare password"),
    (r"podtcp|compshare", "old pod host"),
    (r"gpushare\.com", "gpushare host"),
    (r"hy-tmp", "cluster scratch path"),
    (r"/root/knn", "cluster absolute path"),
    (r"ghp_[A-Za-z0-9]{20,}", "GitHub token"),
    (r"BEGIN [A-Z ]*PRIVATE KEY", "private key"),
    (r"sshpass|--password", "password on command line"),
    (r"C:\\\\Users\\\\Anonymous", "local absolute path"),
]

SKIP_DIRS = {"_assets", "_assets_extra", ".git", "__pycache__", "data", "runs", "work"}
SKIP_FILES = {Path("scripts/check_secrets.py")}  # the scanner itself holds the patterns
TEXT_SUFFIX = {".py", ".md", ".json", ".txt", ".sh", ".yml", ".yaml", ".gitignore", ""}
MAX_BYTES = 4 << 20


def main() -> int:
    hits: list[tuple[Path, int, str, str]] = []
    scanned = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or rel in SKIP_FILES:
            continue
        if p.suffix.lower() not in TEXT_SUFFIX or p.stat().st_size > MAX_BYTES:
            continue
        scanned += 1
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for pat, why in PATTERNS:
                if re.search(pat, line):
                    hits.append((p.relative_to(ROOT), i, why, line.strip()[:120]))

    for rel, ln, why, line in hits:
        print(f"[LEAK] {rel}:{ln}  ({why})  {line}")
    print(f"\nscanned {scanned} text file(s); {len(hits)} finding(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
