"""Upload DSR release assets with curl (resumable, per-file timeout, size check).

`gh release upload` hangs indefinitely on multi-hundred-MB files through the local
proxy, so this talks to the REST endpoint directly:

    POST https://uploads.github.com/repos/<repo>/releases/<id>/assets?name=<name>
    Authorization: Bearer <token>   Content-Type: application/octet-stream

The token comes from `gh auth token`; the release id from the release tag.
Existing assets with the same size are skipped; `--clobber` deletes before upload.

Usage:
    python scripts/upload_release_assets_curl.py [--tag v1.0] [--only SUBSTR ...]
                                                 [--timeout 3600] [--delete-only]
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
ASSETS = ROOT / "_assets"
# The local proxy (Clash-style, 127.0.0.1:3067) stalls partway through large
# bodies: curl keeps the socket open but never reads another byte.  Direct is
# both faster here (3-4 MB/s) and stable, so it is the default; pass --proxy to
# fall back to the tunnel.
PROXY_DEFAULT = ""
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
    """Stream the file with `-T` (PUT + method override).

    `--data-binary @file` buffers the whole body first and then hangs without
    ever sending a byte once the file passes a few hundred MB, so we stream
    instead.  `-X POST` keeps the verb GitHub expects while `-T` supplies the
    body from disk.
    """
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
        return True, f"{j['size']/1e6:.1f} MB in {dt:.0f}s ({j['size']/max(dt,1)/1e6:.2f} MB/s)"
    return False, f"unexpected reply: {json.dumps(j)[:240]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--delete-only", action="store_true")
    ap.add_argument("--proxy", default=PROXY_DEFAULT,
                    help="use this HTTP proxy (default: direct, see comment above)")
    args = ap.parse_args()

    global PROXY
    PROXY = args.proxy
    print(f"[net] {'proxy ' + PROXY if PROXY else 'direct'}")

    tok = token()
    rid = release_id(args.tag, tok)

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
    names.sort(key=lambda n: (ASSETS / n).stat().st_size)

    have = assets_of(rid, tok)
    print(f"[state] release {args.tag} id={rid} has {len(have)} asset(s)")

    if args.delete_only:
        for name in names:
            if name in have:
                delete_asset(have[name]["id"], tok)
                print(f"[del]  {name}")
        print("[done] deletion only")
        return 0

    ok = skip = fail = 0
    for name in names:
        path = ASSETS / name
        if not path.exists():
            print(f"[miss] {name}")
            fail += 1
            continue
        size = path.stat().st_size
        cur = have.get(name)
        # `state: starter` means GitHub created the record but never received the
        # body — `gh release upload` leaves exactly these behind when it hangs, and
        # they already carry the final size, so a size-only check would skip them.
        if cur and cur["size"] == size and cur.get("state") == "uploaded":
            print(f"[skip] {name} ({size:,})")
            skip += 1
            continue
        for attempt in range(1, args.retries + 1):
            if cur:
                delete_asset(cur["id"], tok)
                print(f"[del]  stale {name} ({cur['size']:,})")
            print(f"[up]   {name} ({size/1e6:.1f} MB) attempt {attempt}", flush=True)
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
