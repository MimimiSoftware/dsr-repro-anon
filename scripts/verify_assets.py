"""Verify that every released asset matches _assets/SHA256SUMS.txt."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "_assets"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    expected = {}
    for line in (ASSETS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest

    bad = 0
    for name, want in sorted(expected.items()):
        p = ASSETS / name
        if not p.exists():
            print(f"[MISSING] {name}")
            bad += 1
            continue
        got = sha256(p)
        ok = got == want
        bad += 0 if ok else 1
        print(f"[{'ok' if ok else 'BAD'}] {name} {p.stat().st_size / 2**20:.1f} MiB")

    extra = {p.name for p in ASSETS.glob("*.tar.gz")} - set(expected)
    for name in sorted(extra):
        print(f"[UNLISTED] {name}")
        bad += 1

    print(f"verified {len(expected)} asset(s), {bad} problem(s)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
