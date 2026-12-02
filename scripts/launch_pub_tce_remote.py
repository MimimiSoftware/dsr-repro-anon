# -*- coding: utf-8 -*-
"""One-shot launcher for the public-split GDELT x TCompoundE run.

Does the whole "server is up, go" sequence in one command:
    probe -> mkdir -> put bundle -> extract -> symlink pubdata/GDELT -> bash -n
    -> launch tmux (default: seed 0 only)

Credentials come from the environment used by scripts/remote_dsr.py:
    DSR_HOST / DSR_PORT / DSR_USER / DSR_PASS

Examples:
    python scripts/launch_pub_tce_remote.py --seeds "0"
    python scripts/launch_pub_tce_remote.py --seeds "0 1 2" --session pubtce
    python scripts/launch_pub_tce_remote.py --seeds "0" --dry-run     # print only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
REMOTE_DSR = REPO / "scripts" / "remote_dsr.py"
BUNDLE = REPO / "dist" / "pub_tce_bundle.tar.gz"
ROOT = "/root/dsr"


def rd(action: str, **kw) -> subprocess.CompletedProcess:
    cmd = [PY, str(REMOTE_DSR), action]
    for k, v in kw.items():
        cmd += [f"--{k}", str(v)]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0", help='space separated, e.g. "0" or "0 1 2"')
    ap.add_argument("--session", default="pubtce")
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    for k in ("DSR_HOST", "DSR_PORT", "DSR_USER", "DSR_PASS"):
        if not os.environ.get(k):
            raise SystemExit(f"missing env {k} (see docs/公开划分TCompoundE_上机手册.md)")
    bundle = Path(a.bundle)
    if not bundle.exists():
        raise SystemExit(f"bundle not found: {bundle} (run scripts/pack_pub_tce.py)")

    steps = [
        ("probe", dict()),
        ("exec", dict(cmd=f"mkdir -p {ROOT} && df -h / | tail -1 && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader")),
        ("put", dict(local=str(bundle), remote=f"{ROOT}/pub_tce_bundle.tar.gz")),
        ("exec", dict(cmd=f"cd {ROOT} && tar xzf pub_tce_bundle.tar.gz && [ -d pubdata/GDELT ] || ln -sfn ../data/GDELT_public pubdata/GDELT ; ls -l pubdata/GDELT/metadata_clean.json")),
        ("exec", dict(cmd=f"cd {ROOT} && bash -n scripts/_pub_tce.sh && echo SYNTAX_OK")),
    ]
    launch = (
        f"cd {ROOT} && tmux kill-session -t {a.session} 2>/dev/null; "
        f"tmux new-session -d -s {a.session} 'cd {ROOT} && SEEDS=\"{a.seeds}\" bash scripts/_pub_tce.sh "
        f"> work/pub_tce_s0.log 2>&1' ; sleep 20 ; tmux ls ; tail -5 work/pub_tce_s0.log"
    )
    steps.append(("exec", dict(cmd=launch, timeout=180)))

    for action, kw in steps:
        printable = f"remote_dsr.py {action} " + " ".join(f"--{k} {str(v)[:120]}" for k, v in kw.items())
        print(f"\n>>> {printable}")
        if a.dry_run:
            continue
        r = rd(action, **kw)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if out:
            print(out[-3000:])
        if r.returncode != 0:
            print(f"[FAIL rc={r.returncode}] {err[-1500:]}", file=sys.stderr)
            if action == "exec" and "SYNTAX_OK" in printable:
                raise SystemExit(3)
            raise SystemExit(r.returncode)

    print(f"\n[done] tmux session '{a.session}' launched with SEEDS='{a.seeds}'."
          f"  Watch: remote_dsr.py exec --cmd 'tail -20 {ROOT}/work/pub_tce_s0.log'")


if __name__ == "__main__":
    main()
