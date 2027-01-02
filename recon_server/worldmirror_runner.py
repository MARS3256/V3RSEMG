"""WorldMirror runner — earlier WorldMirror 1.0/2.0 are excluded by 'only later than Solv3R';

WorldMirror 3 (2612.30758) is paper-only: code and weights not yet released.
"""

from __future__ import annotations

from recon_server.errors import RunnerError


class WorldMirrorRunner:
    """Placeholder for WorldMirror: release-gated until code/weights ship."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        raise RunnerError(
            "WorldMirror is release-gated: WorldMirror 3 (arXiv:2612.30758) is paper-only and "
            "its code/weights are not yet released (github.com/Wang-pengfei/WorldMirror-3 marks "
            "them 'not yet available'). Pick solv3r (default) or dvlt instead."
        )
