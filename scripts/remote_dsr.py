"""Minimal SSH/SFTP helper for the DSR experiment server.

Usage:
    python scripts/remote_dsr.py probe
    python scripts/remote_dsr.py exec  --cmd "nvidia-smi"
    python scripts/remote_dsr.py script --local scripts/_remote_xxx.sh
    python scripts/remote_dsr.py put   --local dist/bundle.tar.gz --remote /root/dsr/bundle.tar.gz
    python scripts/remote_dsr.py get   --remote /root/dsr/results/x.json --local results/local/x.json

Credentials come from the environment (DSR_HOST / DSR_PORT / DSR_USER / DSR_PASS) so
nothing secret is written to the repo.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import paramiko

HOST = os.environ.get("DSR_HOST", "")
PORT = int(os.environ.get("DSR_PORT", "22"))
USER = os.environ.get("DSR_USER", "root")
PASS = os.environ.get("DSR_PASS", "")


def connect(retries: int = 4) -> paramiko.SSHClient:
    last = None
    for i in range(retries):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(
                HOST, port=PORT, username=USER, password=PASS,
                timeout=30, banner_timeout=60, auth_timeout=60,
                allow_agent=False, look_for_keys=False,
            )
            return c
        except Exception as ex:  # noqa: BLE001 - transient network
            last = ex
            print(f"[retry {i + 1}/{retries}] {type(ex).__name__}: {ex}", flush=True)
            time.sleep(3 * (i + 1))
    raise SystemExit(f"cannot connect: {last}")


def run(c: paramiko.SSHClient, cmd: str, timeout: float = 600.0) -> int:
    chan = c.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = b""
    while True:
        if chan.recv_ready():
            out += chan.recv(65536)
        elif chan.exit_status_ready():
            while chan.recv_ready():
                out += chan.recv(65536)
            break
        else:
            time.sleep(0.05)
    sys.stdout.write(out.decode("utf-8", "replace"))
    sys.stdout.flush()
    return chan.recv_exit_status()


def put(c: paramiko.SSHClient, local: Path, remote: str) -> None:
    total = local.stat().st_size
    sftp = c.open_sftp()
    t0 = time.time()
    last = 0.0

    def cb(done: int, _total: int) -> None:
        nonlocal last
        now = time.time()
        if now - last < 5:
            return
        last = now
        pct = 100.0 * done / max(total, 1)
        rate = done / 2**20 / max(now - t0, 1e-6)
        print(f"[put] {pct:5.1f}% {done / 2**20:8.1f}/{total / 2**20:.1f} MiB {rate:6.2f} MiB/s", flush=True)

    sftp.put(str(local), remote, callback=cb, confirm=True)
    sftp.close()
    print(f"[put] done in {time.time() - t0:.0f}s -> {remote}", flush=True)


def get(c: paramiko.SSHClient, remote: str, local: Path) -> None:
    sftp = c.open_sftp()
    local.parent.mkdir(parents=True, exist_ok=True)
    sftp.get(remote, str(local))
    sftp.close()
    print(f"[get] {remote} -> {local} ({local.stat().st_size:,} B)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["probe", "exec", "script", "put", "get"])
    ap.add_argument("--cmd", default="")
    ap.add_argument("--local", default="")
    ap.add_argument("--remote", default="")
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    if not (HOST and PASS):
        raise SystemExit("set DSR_HOST / DSR_PORT / DSR_USER / DSR_PASS in the environment")

    c = connect()
    try:
        if args.action == "probe":
            for cmd in [
                "hostname",
                "nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader",
                "nproc",
                "free -g | head -2",
                "df -h / | tail -1",
                "python3 -c 'import torch;print(torch.__version__, torch.cuda.is_available())' 2>&1 | tail -1",
                "tmux ls 2>&1 | head -5",
                "pgrep -af 'python' | head -10",
            ]:
                print(f"$ {cmd}")
                run(c, cmd, 120)
                print("-" * 60)
        elif args.action == "exec":
            if not args.cmd:
                raise SystemExit("--cmd required")
            raise SystemExit(run(c, args.cmd, args.timeout))
        elif args.action == "script":
            src = Path(args.local)
            remote = args.remote or f"/root/_run_{src.stem}.sh"
            put(c, src, remote)
            run(c, f"sed -i 's/\\r$//' {remote}")
            rc = run(c, f"bash -n {remote} && echo SYNTAX_OK", 120)
            if rc != 0:
                raise SystemExit("syntax check failed")
            raise SystemExit(run(c, f"bash {remote}", args.timeout))
        elif args.action == "put":
            put(c, Path(args.local), args.remote)
        elif args.action == "get":
            get(c, args.remote, Path(args.local))
    finally:
        c.close()


if __name__ == "__main__":
    main()
