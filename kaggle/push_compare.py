"""Headless helper for the comparison kernel (marsvxi3/v3rsemg-compare).

  python kaggle\\push_compare.py push     # run all pending cells on T4
  python kaggle\\push_compare.py status
  python kaggle\\push_compare.py output   # pull /kaggle/working -> output/compare/
  python kaggle\\push_compare.py logs
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
SLUG = "marsvxi3/v3rsemg-compare"
OUT = os.path.join(ROOT, "output", "compare")


def _k(*a):
    print("$ kaggle", *a, flush=True)
    subprocess.run(["kaggle", *a], check=True)


def push():
    d = tempfile.mkdtemp()
    shutil.copy(os.path.join(SRC, "kernel-metadata-compare.json"), os.path.join(d, "kernel-metadata.json"))
    shutil.copy(os.path.join(SRC, "run_compare.py"), os.path.join(d, "run_compare.py"))
    _k("kernels", "push", "-p", d, "-t", "3600", "--accelerator", "NvidiaTeslaT4")


def status():
    _k("kernels", "status", SLUG)


def output():
    os.makedirs(OUT, exist_ok=True)
    _k("kernels", "output", SLUG, "-p", OUT)


def logs():
    _k("kernels", "logs", SLUG)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "push"
    {"push": push, "status": status, "output": output, "logs": logs}.get(cmd, push)()