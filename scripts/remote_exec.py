"""Run a PowerShell script on a remote Windows host over ssh, quoting-safe.

Nested quoting through ssh -> PowerShell is error-prone; this helper encodes
the script as UTF-16LE base64 and uses ``powershell -EncodedCommand`` so the
script arrives byte-exact.

Usage:
  python scripts/remote_exec.py --host 1@100.70.231.35 --script "nvidia-smi"
"""
from __future__ import annotations

import argparse
import base64
import subprocess


def run_remote_ps(host: str, script: str, timeout: int = 120) -> tuple[int, str, str]:
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host,
           f"powershell -NoProfile -EncodedCommand {encoded}"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="1@100.70.231.35")
    ap.add_argument("--script", required=True)
    ap.add_argument("--timeout", type=int, default=120)
    a = ap.parse_args()
    rc, out, err = run_remote_ps(a.host, a.script, a.timeout)
    print(out)
    if err:
        print(err[-2000:])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
