"""Headless Kaggle helper: push the src/ script kernel, poll status, pull output.

Usage (from the repo root D:\\Study\\Caps\\V3RSEMG):
  python kaggle\\push.py push     # upload + run on 2x T4
  python kaggle\\push.py status   # queued | running | complete | error
  python kaggle\\push.py output   # download /kaggle/working -> output/out/
  python kaggle\\push.py logs     # tail the run log
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
KERNEL = "marsvxi3/v3rsemg-immediate"
OUT = os.path.join(ROOT, "output", "out")


def _k(*args: str) -> None:
    print("$ kaggle", *args, flush=True)
    subprocess.run(["kaggle", *args], check=True)


def push() -> None:
    # Default GPU pool (enable_gpu in kernel-metadata.json); the T4x2 pool has been congested.
    _k("kernels", "push", "-p", SRC, "-t", "3600", "--accelerator", "NvidiaTeslaT4")


def status() -> None:
    _k("kernels", "status", KERNEL)


def output() -> None:
    os.makedirs(OUT, exist_ok=True)
    _k("kernels", "output", KERNEL, "-p", OUT)


def logs() -> None:
    _k("kernels", "logs", KERNEL)


def watch(poll_s: int = 30) -> None:
    """Push, then poll until complete/error, then pull output."""
    push()
    while True:
        status()
        time.sleep(poll_s)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "push"
    {"push": push, "status": status, "output": output, "logs": logs, "watch": watch}.get(
        cmd, push)()