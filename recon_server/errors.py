"""One error type shared by every reconstruction runner (server turns it into ok=false replies)."""

from __future__ import annotations


class RunnerError(RuntimeError):
    """Raised when the device, a model package or its weights are not usable."""
