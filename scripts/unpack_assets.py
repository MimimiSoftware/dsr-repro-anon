#!/usr/bin/env python3
"""Unpack the released assets into `data/` and `runs/`.

The archives under `_assets/` are only needed to *ship* the repository; after one
unpack you can delete them to save ~3 GB.

    python scripts/unpack_assets.py            # unpack everything not yet present
    python scripts/unpack_assets.py --check    # only verify sha256, unpack nothing
    python scripts/unpack_assets.py --force    # re-unpack over existing files

Archive layout (already repo-relative, so it extracts in place):

    data_ICEWS14.tar.gz            -> data/ICEWS14/{train,valid,test,to_skip,...}.pickle
    data_GDELT_public.tar.gz       -> data/GDELT_public/...
    ckpt_TeRDy_ICEWS14_s0.tar.gz   -> runs/TeRDy_ICEWS14_seed0/{best.pt,config.json}
"""
from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "_assets"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sums() -> dict[str, str]:
    out = {}
    for line in (ASSETS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def target_exists(members: list[tarfile.TarInfo]) -> bool:
    return all((ROOT / m.name).exists() for m in members if m.isfile())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify checksums only")
    ap.add_argument("--force", action="store_true", help="re-extract over existing files")
    args = ap.parse_args()

    if not ASSETS.exists():
        print(f"no {ASSETS.relative_to(ROOT)}/ — download the release assets first")
        return 1

    sums = load_sums()
    bad = 0
    for name, want in sorted(sums.items()):
        p = ASSETS / name
        if not p.exists():
            print(f"[MISSING] {name}")
            bad += 1
            continue
        got = sha256(p)
        if got != want:
            print(f"[BAD]     {name}  {got[:12]} != {want[:12]}")
            bad += 1
        else:
            print(f"[ok]      {name}")
    if bad:
        print(f"{bad} bad archive(s) — fix before unpacking")
        return 1
    if args.check:
        print(f"all {len(sums)} archive(s) verified")
        return 0

    for name in sorted(sums):
        p = ASSETS / name
        with tarfile.open(p) as t:
            members = t.getmembers()
            if target_exists(members) and not args.force:
                print(f"[skip]    {name} (already unpacked)")
                continue
            t.extractall(ROOT, filter="data")
            print(f"[unpack]  {name} -> {len([m for m in members if m.isfile()])} file(s)")

    print("\ndone. `python repro.py check` should now print PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
