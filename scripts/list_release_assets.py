"""List the assets of a release, with state and byte totals.

    python scripts/list_release_assets.py [tag]

Private repos answer 404 without a bearer token, so the token is taken from
`gh auth token`. Set `GH_BIN` if `gh` is not on PATH; set `DSR_PROXY` if you
need an HTTP proxy to reach GitHub.
"""
import json
import os
import shutil
import subprocess
import sys

GH = os.environ.get("GH_BIN") or shutil.which("gh") or "gh"
CURL = shutil.which("curl") or "curl"
REPO = os.environ.get("DSR_REPO", "anonymous/dsr-repro")
PROXY = os.environ.get("DSR_PROXY", "")
ENV = dict(os.environ)
for _k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
    ENV.pop(_k, None)
if PROXY:
    ENV["HTTPS_PROXY"] = ENV["HTTP_PROXY"] = PROXY


def _token() -> str:
    p = subprocess.run([GH, "auth", "token"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.stdout.strip()


def _curl_args() -> list:
    return ["--proxy", PROXY] if PROXY else []


def get(path: str):
    p = subprocess.run([CURL, "-sS", "--max-time", "60", *_curl_args(),
                        "-H", f"Authorization: Bearer {_token()}",
                        f"https://api.github.com{path}"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=ENV)
    return json.loads(p.stdout)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "v1.0"
    rel = get(f"/repos/{REPO}/releases/tags/{tag}")
    rid = rel["id"]
    assets = get(f"/repos/{REPO}/releases/{rid}/assets?per_page=100")
    print(f"repo={REPO} tag={tag} id={rid} name={rel['name']!r} draft={rel['draft']}")
    print(f"assets n={len(assets)} bytes={sum(a['size'] for a in assets):,}")
    for a in sorted(assets, key=lambda x: -x["size"]):
        print(f"  {a['size']:>13,}  {a['state']:<10} {a['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
