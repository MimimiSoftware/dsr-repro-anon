"""Upload the rank-4000 TCompoundE checkpoints as Release v1.2-r4000.

The two run dirs were produced on a rented 3090 for review item 4 / plan step P1
(second backbone with more capacity). They live only on that pod, so they are
archived here before it is released.

`gh release upload` hangs indefinitely on multi-hundred-MB bodies through the
local proxy, so talk to the REST endpoint directly and use `curl -T` (streamed
PUT-style body) rather than `--data-binary @file`, which stalls on large files.

Usage:
    python scripts/upload_v12_r4000.py [--tag v1.2-r4000] [--dry-run]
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
ASSETS = ROOT / "dist"
UPLOAD_TIMEOUT = 3600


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
    env = dict(os.environ)
    env.pop("HTTPS_PROXY", None)
    env.pop("HTTP_PROXY", None)
    p = subprocess.run([CURL, "-sS", "--max-time", "60",
                        "-H", f"Authorization: Bearer {tok}",
                        "-H", "Accept: application/vnd.github+json",
                        f"https://api.github.com{path}"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if p.returncode != 0:
        raise RuntimeError(f"api {path}: {p.stderr.strip()[:200]}")
    return json.loads(p.stdout)


def release_id(tag: str, tok: str) -> int:
    return int(api(f"/repos/{REPO}/releases/tags/{tag}", tok)["id"])


def assets_of(rid: int, tok: str) -> dict[str, dict]:
    items = api(f"/repos/{REPO}/releases/{rid}/assets?per_page=100", tok)
    return {a["name"]: a for a in items}


def upload(rid: int, path: Path, tok: str) -> None:
    env = dict(os.environ)
    env.pop("HTTPS_PROXY", None)
    env.pop("HTTP_PROXY", None)
    url = (f"https://uploads.github.com/repos/{REPO}/releases/{rid}/assets"
           f"?name={path.name}")
    cmd = [CURL, "-sS", "--max-time", str(UPLOAD_TIMEOUT), "-X", "POST",
           "-H", f"Authorization: Bearer {tok}",
           "-H", "Content-Type: application/octet-stream",
           "-T", str(path), url]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"upload {path.name}: {p.stderr.strip()[:300]}")
    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"upload {path.name}: bad response {p.stdout[:300]}")
    if "id" not in doc:
        raise RuntimeError(f"upload {path.name}: {doc}")
    mib = path.stat().st_size / 2 ** 20
    print(f"[up] {path.name}  {mib:.1f} MiB in {dt:.0f}s "
          f"({mib / max(dt, 1e-9):.2f} MiB/s)  state={doc.get('state')}")
    if doc.get("size") != path.stat().st_size:
        raise RuntimeError(f"size mismatch: {doc.get('size')} != {path.stat().st_size}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.2-r4000")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(ASSETS.glob("p1_r4000.tar.gz")) + sorted(
        ASSETS.glob("SHA256SUMS_v1.2.txt"))
    if not files:
        sys.exit(f"no assets found under {ASSETS}")

    tok = token()
    rid = release_id(args.tag, tok)
    have = assets_of(rid, tok)
    print(f"[release] {args.tag} id={rid} existing assets={list(have)}")

    for f in files:
        size = f.stat().st_size
        cur = have.get(f.name)
        if cur and cur.get("size") == size and cur.get("state") == "uploaded":
            print(f"[skip] {f.name} already uploaded ({size} B)")
            continue
        if args.dry_run:
            print(f"[dry] would upload {f.name} ({size} B)")
            continue
        upload(rid, f, tok)

    final = assets_of(rid, tok)
    ok = all(a.get("state") == "uploaded" for a in final.values())
    for name, a in sorted(final.items()):
        print(f"[asset] {a['state']:<10} {a['size']:>12,}  {name}")
    print("[done] all uploaded" if ok else "[warn] some assets not uploaded")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
