"""V3R desktop app: choose a video or stream, press Start, watch rescue targets appear on a live map.

The V3RApp implementation now lives in :mod:`app.core.app`; this module is a thin compatibility shim
so existing ``import app.window`` references keep working.
"""

from app.core.app import V3RApp, main  # noqa: F401

__all__ = ["V3RApp", "main"]
