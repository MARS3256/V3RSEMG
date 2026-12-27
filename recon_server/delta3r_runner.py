"""Delta3R runner — model not yet released (github.com/Wang-pengfei/WorldMirror-3).

Kept as a registry entry so the dropdown shows it; selecting it raises a clear RunnerError
instead of skipping silently.
"""

from __future__ import annotations

from recon_server.errors import RunnerError


class Delta3RRunner:
    """Placeholder for Delta3R (2612.31363): weights/code not yet available."""

    def __init__(self, device_name: str, checkpoint: str, image_size: int, preset: str) -> None:
        raise RunnerError(
            "Delta3R is release-gated: model weights and code are not yet publicly released "
            "(github.com/Wang-pengfei/WorldMirror-3 marks them 'not yet available'). "
            "Pick solv3r (default) or dvlt instead."
        )
