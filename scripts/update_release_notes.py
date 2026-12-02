"""Update the release notes body from docs/release_notes_v1.0.md.

`gh release edit --notes-file` also works, but it goes through the same code path
that stalled on large assets; a plain PATCH with a JSON body is predictable.

Usage:
    python scripts/update_release_notes.py [--tag v1.0]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CURL = shutil.which("curl") or "curl"
GH = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"
REPO = "anonymous/dsr-repro"
ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "docs" / "release_notes_v1.0.md"


def token() -> str:
    env = dict(os.environ)
    env.pop("HTTPS_PROXY", None)
    env.pop("HTTP_PROXY", None)
    p = subprocess.run([GH, "auth", "token"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1.0")
    ap.add_argument("--notes", default=str(NOTES))
    args = ap.parse_args()

    body = Path(args.notes).read_text(encoding="utf-8")
    tok = token()

    # PATCH needs the numeric release id; /releases/tags/<tag> is read-only.
    g = subprocess.run([CURL, "-sS", "--max-time", "60",
                        "-H", f"Authorization: Bearer {tok}",
                        "-H", "Accept: application/vnd.github+json",
                        f"https://api.github.com/repos/{REPO}/releases/tags/{args.tag}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        rid = json.loads(g.stdout)["id"]
    except Exception:
        print("cannot resolve release id:", g.stdout[:300])
        return 1

    payload = ROOT / "work" / "_rel_body.json"
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_text(json.dumps({"body": body}, ensure_ascii=False), encoding="utf-8")

    p = subprocess.run([CURL, "-sS", "--max-time", "120", "-X", "PATCH",
                        "-H", f"Authorization: Bearer {tok}",
                        "-H", "Accept: application/vnd.github+json",
                        "-H", "Content-Type: application/json; charset=utf-8",
                        "--data-binary", f"@{payload}",
                        f"https://api.github.com/repos/{REPO}/releases/{rid}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        j = json.loads(p.stdout)
    except Exception:
        print("non-json reply:", p.stdout[:300], p.stderr[:200])
        return 1
    if "id" not in j:
        print("update failed:", json.dumps(j)[:400])
        return 1
    print(f"updated release {j['tag_name']} id={j['id']} body_chars={len(j['body'])}")
    payload.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
