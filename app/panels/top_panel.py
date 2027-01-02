"""Top panel: window header (title + status pill + state/text labels)."""

from __future__ import annotations

import tkinter as tk
from typing import TYPE_CHECKING

from app import theme
from app.theme import BG, MUTED, label
from app.widgets import StatusPill

if TYPE_CHECKING:
    from app.core.app import V3RApp


class TopPanel:
    """The window header: V3R title, status pill and the state/text labels."""

    def __init__(self, app: V3RApp, root: tk.Tk) -> None:
        """Build the header inside *root*; *app* supplies _status and holds pill/state_label/text_label."""
        self.app = app
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=16, pady=14)
        label(header, "V3R", 24, theme.ACCENT, True, bg=BG).pack(side="left")
        titles = tk.Frame(header, bg=BG)
        titles.pack(side="left", padx=12)
        label(titles, "RESCUE MAPPER  2.0", 13, theme.TEXT, True, bg=BG).pack(anchor="w")
        label(
            titles,
            "Drone video  ·  Solv3R 3D  ·  people, animals & obstacles located",
            9,
            MUTED,
            bg=BG,
        ).pack(anchor="w")
        app.pill = StatusPill(header)
        app.pill.pack(side="right")
        status = tk.Frame(header, bg=BG)
        status.pack(side="right", padx=(0, 14))
        app.state_label = label(status, "Ready", 10, theme.TEXT, True, bg=BG, anchor="e")
        app.state_label.pack(fill="x")
        app.text_label = label(status, "Choose a video, then press START.", 9, MUTED, bg=BG, anchor="e")
        app.text_label.pack(fill="x")
