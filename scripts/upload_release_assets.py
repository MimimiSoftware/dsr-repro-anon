"""Upload DSR release assets to GitHub, sequentially, with retry and progress log.

Usage:  python scripts/upload_release_assets.py [--tag v1.0] [--only NAME ...]
Reads `_assets/SHA256SUMS.txt`, skips assets already present on the release with
the same size, uploads the rest one at a time (gh release upload --clobber),
verifying the remote size after each file.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

GH = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"
REPO = "anonymous/dsr-repro"
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "_assets"
PROXY = os.environ.get("DSR_PROXY", "")  # empty = direct


def env() -> dict:
    e = dict(os.environ)
    e["HTTPS_PROXY"] = PROXY
    e["HTTP_PROXY"] = PROXY
    return e


def gh(args: list[str], timeout: int = 7200) -> subprocess.CompletedProcess:
    return subprocess.run([GH, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env(),
                          timeout=timeout)


def remote_assets(tag: str) -> dict[str, int]:
    p = gh(["api", f"repos/{REPO}/releases/tags/{tag}"])
    if p.returncode != 0:
        print("[err] list release:", p.stderr.strip()[:300])
        return {}
    return {a["name"]: a["size"] for a in json.loads(p.stdout)["assets"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    sums = {}
    for line in (ASSETS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest

    names = sorted(sums)
    if args.only:
        want = [n for n in names if any(o in n for o in args.only)]
        names = want or names
    # small first so failures show up early
    names.sort(key=lambda n: (ASSETS / n).stat().st_size)

    done = remote_assets(args.tag)
    print(f"[state] remote has {len(done)} asset(s), {len(names)} candidate(s)")

    ok = skip = fail = 0
    for name in names:
        path = ASSETS / name
        if not path.exists():
            print(f"[miss] {name} not in {ASSETS}")
            fail += 1
            continue
        size = path.stat().st_size
        if done.get(name) == size:
            print(f"[skip] {name} ({size:,}) already uploaded")
            skip += 1
            continue
        for attempt in range(1, args.retries + 1):
            t0 = time.time()
            print(f"[up]   {name} ({size/1e6:.1f} MB) attempt {attempt}", flush=True)
            p = gh(["release", "upload", args.tag, "--repo", REPO, "--clobber", str(path)])
            dt = time.time() - t0
            if p.returncode == 0:
                got = remote_assets(args.tag).get(name)
                if got == size:
                    print(f"[ok]   {name} in {dt:.1f}s ({size/dt/1e6:.2f} MB/s)", flush=True)
                    ok += 1
                    break
                print(f"[warn] {name} remote size {got} != {size}", flush=True)
            else:
                print(f"[fail] {name} attempt {attempt}: {p.stderr.strip()[:300]}", flush=True)
            if attempt == args.retries:
                fail += 1
            else:
                time.sleep(10)

    total = remote_assets(args.tag)
    print(f"\n[summary] uploaded={ok} skipped={skip} failed={fail} "
          f"remote_count={len(total)} remote_bytes={sum(total.values()):,}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
