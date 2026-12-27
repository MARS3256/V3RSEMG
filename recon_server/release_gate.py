"""Release gate: models whose code or weights are not public fail loudly, never silently."""

from __future__ import annotations

from recon_server.errors import RunnerError


def gate_error(name: str, why: str) -> RunnerError:
    """Return the error raised when a release-gated engine is forced."""
    return RunnerError(
        f"{name} is release-gated: {why}. It stays in the dropdown so the reason is visible, "
        "but selecting it fails here until the release lands."
    )
