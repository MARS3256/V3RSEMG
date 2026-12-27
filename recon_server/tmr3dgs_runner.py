"""ReMemSplat / TMR-3DGS runner — released code (Apache-2.0) but CC BY-NC 4.0 weights.

Release-gated until the user accepts the non-commercial licence (like Memor, §0.6 already-verified).
"""

from __future__ import annotations

from recon_server.errors import RunnerError


class Tmr3dgsRunner:
    """Placeholder for ReMemSplat (arXiv:2612.17335, cvlab-kaist/ReMemSplat)."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        raise RunnerError(
            "ReMemSplat TMR-3DGS is release-gated: its weights are CC BY-NC 4.0 "
            "(non-commercial only; honggyuAn/ReMemSplat) and acceptance has not been recorded. "
            "Pick solv3r (default), dvlt or Memor instead."
        )
