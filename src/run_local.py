"""Local entrypoint (AMD RX 5700 XT / CPU, low-end 4 GB preset).

CUDA-only methods (M1/M3) raise a clear error here; M4 (and M2 on CPU) still run.
Usage:  python run_local.py [frames-or-video]
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v3rsemg.config import Config  # noqa: E402
from v3rsemg.pipeline import run_all  # noqa: E402


def main() -> None:
    cfg = Config(preset="local4gb")
    here = os.path.dirname(os.path.abspath(__file__))
    frames = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "sample.mp4")
    if not os.path.isfile(frames):
        frames = os.path.join(here, "..", "data", "samples", "sample.mp4")
    print(f"[local] cfg={cfg.summary()} frames={frames}", flush=True)
    # local AMD/CPU: only M4 is guaranteed; try M2 on CPU, skip CUDA-only M1/M3
    methods = ("M4", "M2") if not _cuda() else ("M4", "M1", "M3", "M2")
    results, df = run_all(cfg, frames, methods=methods, device=_device(), do_cap=False)
    print("\n[local] ledger:\n", df.to_string(), flush=True)


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _device() -> str:
    return "cuda" if _cuda() else "cpu"


if __name__ == "__main__":
    main()