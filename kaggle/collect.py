"""Archive a Kaggle kernel run's FULL output + log + status into results/<run>/ for analysis.

Usage (from the repo root):
  python kaggle\\collect.py            # collect the latest run into a timestamped folder
  python kaggle\\collect.py <slug>     # collect a specific kernel slug
"""
from __future__ import annotations

import datetime
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "marsvxi3/v3rsemg-immediate"


def _cap(args: list[str]) -> str:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True).stdout


def collect(slug: str = SLUG) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(ROOT, "output", "results", f"{slug.split('/')[-1]}_{ts}")
    out = os.path.join(dest, "out")
    os.makedirs(out, exist_ok=True)
    print(f"[collect] {slug} -> {dest}", flush=True)
    subprocess.run(["kaggle", "kernels", "output", slug, "-p", out], check=False)
    with open(os.path.join(dest, "run.log"), "w", encoding="utf-8") as fh:
        fh.write(_cap(["kernels", "logs", slug]))
    with open(os.path.join(dest, "status.txt"), "w", encoding="utf-8") as fh:
        fh.write(_cap(["kernels", "status", slug]))
    print(f"[collect] done -> {dest}", flush=True)
    return dest


if __name__ == "__main__":
    import sys

    collect(sys.argv[1] if len(sys.argv) > 1 else SLUG)