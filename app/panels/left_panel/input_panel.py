"""Left-panel Input section: video source, live stream URL, drone altitude and the objects list."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from app import theme
from app.theme import CARD, MUTED, FlatButton, label

if TYPE_CHECKING:
    from app.core.app import V3RApp


class InputPanel:
    """Video / stream / altitude / objects controls (step 1 of the left sidebar)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Build the input card body inside *parent* and wire callbacks to *app*."""
        self.app = app
        self._build_video(parent)
        self._build_stream(parent)
        self._build_altitude(parent)

    # ---------- video ----------
    def _build_video(self, parent: tk.Frame) -> None:
        FlatButton(
            parent,
            "Choose video file ...",
            self.app.choose_video,
            theme.RAISED,
            theme.RAISED_HOVER,
            bold=True,
            pady=8,
        ).pack(fill="x")
        self.app.video_label = label(
            parent,
            self.app._short(self.app.settings.video) or "No file chosen",
            9,
            MUTED,
            bg=CARD,
        )
        self.app.video_label.pack(fill="x", pady=(4, 6))

    # ---------- stream ----------
    def _build_stream(self, parent: tk.Frame) -> None:
        label(parent, "or live stream URL", 9, MUTED, bg=CARD).pack(fill="x")
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=(3, 0))
        self.app.stream_var = tk.StringVar(value=self.app.settings.stream)
        ttk.Entry(row, textvariable=self.app.stream_var).pack(side="left", fill="x", expand=True)
        FlatButton(
            row,
            "Check",
            self.app.check_stream,
            theme.RAISED,
            theme.RAISED_HOVER,
            padx=10,
            pady=4,
        ).pack(side="left", padx=(6, 0))
        self.app.stream_label = label(parent, "", 9, MUTED, bg=CARD)  # packed only once a stream is checked
        self.app.stream_connected = False

    # ---------- altitude ----------
    def _build_altitude(self, parent: tk.Frame) -> None:
        label(parent, "Drone height above ground (0 = unknown)", 9, MUTED, bg=CARD).pack(fill="x", pady=(8, 0))
        alt = tk.Frame(parent, bg=CARD)
        alt.pack(fill="x", pady=(3, 0))
        self.app.altitude_var = tk.StringVar(value=f"{self.app.settings.altitude_m:g}")
        ttk.Spinbox(alt, from_=0, to=2000, increment=5, textvariable=self.app.altitude_var, width=6).pack(side="left")
        label(alt, " m", 9, MUTED, bg=CARD).pack(side="left")
        self.app.objects_button = FlatButton(
            alt,
            self.app._objects_text(),
            self.app.open_objects,
            theme.RAISED,
            theme.RAISED_HOVER,
            pady=3,
        )
        self.app.objects_button.pack(side="right")
