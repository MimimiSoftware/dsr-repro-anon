"""End-to-end check: download release assets the way a reader would and verify them.

The repo is private, so `github.com/.../releases/download/<tag>/<file>` answers
404 to token-less curl.  Readers therefore download through the API:

    curl -L -H "Authorization: Bearer $TOKEN" \
         -H "Accept: application/octet-stream" \
         -o <name> https://api.github.com/repos/<repo>/releases/assets/<id>

(or simply `gh release download v1.0 -R <repo>`).  This script exercises exactly
that path, then compares each file against `_assets/SHA256SUMS.txt`.

Note: `api.github.com` redirects to `release-assets.githubusercontent.com`, which
is unreachable from mainland China without a proxy, so this script defaults to the
local proxy for the download leg.

Usage:
    python scripts/verify_release_download.py                # every asset
    python scripts/verify_release_download.py --only data_   # subset
    python scripts/verify_release_download.py --direct       # no proxy
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

CURL = shutil.which("curl") or "curl"
REPO = "anonymous/dsr-repro"
GH = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "_assets"
TMP = ROOT / "work" / "_verify_download"
PROXY_DEFAULT = os.environ.get("DSR_PROXY", "")  # empty = direct


def token() -> str:
    env = dict(os.environ)
    env.pop("HTTPS_PROXY", None)
    env.pop("HTTP_PROXY", None)
    p = subprocess.run([GH, "auth", "token"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def api(path: str, tok: str, net: list[str]):
    p = subprocess.run([CURL, "-sS", "--max-time", "90", *net,
                        "-H", f"Authorization: Bearer {tok}",
                        "-H", "Accept: application/vnd.github+json",
                        f"https://api.github.com{path}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return json.loads(p.stdout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--direct", action="store_true")
    args = ap.parse_args()

    sums: dict[str, str] = {}
    for line in (ASSETS / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest

    names = sorted(sums)
    if args.only:
        names = [n for n in names if any(o in n for o in args.only)]

    TMP.mkdir(parents=True, exist_ok=True)
    tok = token()
    net = [] if args.direct else ["--proxy", PROXY_DEFAULT]
    print(f"[net] {'direct' if args.direct else 'proxy ' + PROXY_DEFAULT}  tag={args.tag}")

    rel = api(f"/repos/{REPO}/releases/tags/{args.tag}", tok, net)
    rid = rel["id"]
    by_name = {a["name"]: a for a in api(f"/repos/{REPO}/releases/{rid}/assets?per_page=100", tok, net)}

    ok = bad = 0
    for name in names:
        meta = by_name.get(name)
        if not meta:
            print(f"[absent] {name}")
            bad += 1
            continue
        if meta["state"] != "uploaded":
            print(f"[state]  {name} is {meta['state']} (never completed)")
            bad += 1
            continue
        dst = TMP / name
        if not (dst.exists() and dst.stat().st_size == meta["size"]):
            t0 = time.time()
            p = subprocess.run([CURL, "-sSL", "--max-time", "3600", *net,
                                "-H", f"Authorization: Bearer {tok}",
                                "-H", "Accept: application/octet-stream",
                                "-o", str(dst),
                                f"https://api.github.com/repos/{REPO}/releases/assets/{meta['id']}"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            dt = time.time() - t0
            if p.returncode != 0 or not dst.exists():
                print(f"[fail]   {name}: {p.stderr.strip()[:160]}")
                bad += 1
                continue
            size = dst.stat().st_size
            print(f"[got]    {name} {size/1e6:.1f} MB in {dt:.0f}s "
                  f"({size/max(dt,1)/1e6:.1f} MB/s)")
        digest = sha256_file(dst)
        if digest == sums[name]:
            print(f"[ok]     {name} sha256 match")
            ok += 1
        else:
            print(f"[bad]    {name} sha256 {digest[:16]} != {sums[name][:16]}")
            bad += 1
        if not args.keep:
            dst.unlink()

    print(f"\n[summary] verified={ok} failed={bad} of {len(names)}")
    if TMP.exists() and not any(TMP.iterdir()):
        TMP.rmdir()
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
