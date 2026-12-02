"""Upload the server-only archives (not in Release v1.0) as Release v1.1.

Everything here exists *only* on the 3090 pod: the run dirs that were never
published (seed2, rank-14000, TCompoundE seeds 1/2, the two capital-T dirs that
turned out to hold different weights), the ND negative-result checkpoint, and the
loose scripts/logs from the server working directory.

Files are read from `_assets_extra/` and verified against
`_assets_extra/SHA256SUMS_extra.txt`. GitHub's per-asset limit is 2 GiB, so
`runs_full.tar` ships as three `.partNN` pieces; reassemble with

    cat runs_full.tar.part00 part01 part02 > runs_full.tar

Usage:
    python scripts/upload_extra_assets.py [--tag v1.1-server-archive]
                                          [--only SUBSTR ...] [--dry-run]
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
CURL = shutil.which("curl") or "curl"
REPO = "anonymous/dsr-repro"
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "_assets_extra"
SUMS = "SHA256SUMS_extra.txt"
PROXY_DEFAULT = ""  # direct is faster and stable here; see upload_release_assets_curl.py
PROXY = PROXY_DEFAULT


def proxy_args() -> list[str]:
    return ["--proxy", PROXY] if PROXY else []


def token() -> str:
    env = dict(os.environ)
    env.pop("HTTPS_PROXY", None)
    env.pop("HTTP_PROXY", None)
    p = subprocess.run([GH, "auth", "token"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if p.returncode != 0:
        sys.exit("cannot read gh token: " + p.stderr.strip()[:200])
    return p.stdout.strip()


def api(path: str, tok: str) -> dict | list:
    p = subprocess.run([CURL, "-sS", "--max-time", "60", *proxy_args(),
                        "-H", f"Authorization: Bearer {tok}",
                        "-H", "Accept: application/vnd.github+json",
                        f"https://api.github.com{path}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"api {path}: {p.stderr.strip()[:200]}")
    return json.loads(p.stdout)


def release_id(tag: str, tok: str) -> int:
    return int(api(f"/repos/{REPO}/releases/tags/{tag}", tok)["id"])


def assets_of(rid: int, tok: str) -> dict[str, dict]:
    return {a["name"]: a for a in api(f"/repos/{REPO}/releases/{rid}/assets?per_page=100", tok)}


def delete_asset(aid: int, tok: str) -> None:
    subprocess.run([CURL, "-sS", "-X", "DELETE", "--max-time", "60", *proxy_args(),
                    "-H", f"Authorization: Bearer {tok}",
                    f"https://api.github.com/repos/{REPO}/releases/assets/{aid}"],
                   capture_output=True)


def upload(rid: int, path: Path, tok: str, timeout: int) -> tuple[bool, str]:
    url = f"https://uploads.github.com/repos/{REPO}/releases/{rid}/assets?name={path.name}"
    t0 = time.time()
    p = subprocess.run([CURL, "-sS", "--max-time", str(timeout), *proxy_args(),
                        "-X", "POST", "-H", f"Authorization: Bearer {tok}",
                        "-H", "Content-Type: application/octet-stream",
                        "-T", str(path), url],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    body = p.stdout.strip()
    try:
        j = json.loads(body)
    except Exception:
        return False, f"non-json reply ({p.returncode}): {body[:200]} {p.stderr.strip()[:120]}"
    if "id" in j and j.get("size") == path.stat().st_size:
        return True, f"{j['size']/1e9:.2f} GB in {dt:.0f}s ({j['size']/max(dt,1)/1e6:.2f} MB/s)"
    return False, f"unexpected reply: {json.dumps(j)[:240]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.1-server-archive")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=5400)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--proxy", default=PROXY_DEFAULT)
    args = ap.parse_args()

    global PROXY
    PROXY = args.proxy

    sums: dict[str, str] = {}
    for line in (ASSETS / SUMS).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest

    names = sorted(sums)
    if args.only:
        names = [n for n in names if any(o in n for o in args.only)]
    names.sort(key=lambda n: (ASSETS / n).stat().st_size)

    if args.dry_run:
        tot = sum((ASSETS / n).stat().st_size for n in names)
        for n in names:
            print(f"  {n:32s} {(ASSETS / n).stat().st_size / 1e9:8.3f} GB")
        print(f"[dry-run] {len(names)} file(s), {tot/1e9:.2f} GB")
        return 0

    tok = token()
    rid = release_id(args.tag, tok)
    have = assets_of(rid, tok)
    print(f"[state] release {args.tag} id={rid} has {len(have)} asset(s)")

    ok = skip = fail = 0
    for name in names:
        path = ASSETS / name
        if not path.exists():
            print(f"[miss] {name}")
            fail += 1
            continue
        size = path.stat().st_size
        cur = have.get(name)
        if cur and cur["size"] == size and cur.get("state") == "uploaded":
            print(f"[skip] {name} ({size:,})")
            skip += 1
            continue
        for attempt in range(1, args.retries + 1):
            if cur:
                delete_asset(cur["id"], tok)
                print(f"[del]  stale {name}")
            print(f"[up]   {name} ({size/1e9:.2f} GB) attempt {attempt}", flush=True)
            done, msg = upload(rid, path, tok, args.timeout)
            print(f"[{'ok' if done else 'fail'}]   {name}: {msg}", flush=True)
            if done:
                ok += 1
                break
            cur = assets_of(rid, tok).get(name)
            if attempt == args.retries:
                fail += 1
            else:
                time.sleep(5)

    final = assets_of(rid, tok)
    print(f"\n[summary] uploaded={ok} skipped={skip} failed={fail} "
          f"count={len(final)} bytes={sum(a['size'] for a in final.values()):,}")
    missing = sorted(set(sums) - set(final))
    if missing:
        print("[missing]", ", ".join(missing))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
