"""Right-panel Targets section: rescue target table with photo preview."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from app import theme
from app.image_panel import ImagePanel
from app.theme import CARD, MUTED, label

if TYPE_CHECKING:
    from app.core.app import V3RApp


class TablePanel:
    """The rescue target table + photo preview (right column, below the map)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Build the table card body inside *parent*; *app* supplies row handlers."""
        self.app = app
        self._build_table(parent)

    def _build_table(self, frame: tk.Frame) -> None:
        app = self.app
        frame.pack(fill="x", pady=(10, 0))
        head = tk.Frame(frame, bg=CARD)
        head.pack(fill="x", padx=12, pady=(8, 4))
        label(head, "RESCUE TARGETS", 11, theme.TEXT, True, bg=CARD).pack(side="left")
        label(
            head,
            "click = photo   double-click = zoom   Ctrl+click 2 = distance   right-click map = base",
            8,
            MUTED,
            bg=CARD,
        ).pack(side="right")
        body = tk.Frame(frame, bg=CARD)
        body.pack(fill="x")
        preview = tk.Frame(body, bg=CARD, width=230, height=170)
        preview.pack(side="right", fill="y", padx=(6, 1), pady=(0, 1))
        preview.pack_propagate(False)
        app.photo = ImagePanel(preview, "Select a target\nto see its photo", CARD)
        app.photo.label.config(cursor="hand2")
        app.photo.label.bind("<Button-1>", app._open_photo)
        from app.core.app import _COLUMNS

        app.table = ttk.Treeview(
            body, columns=[c[0] for c in _COLUMNS], show="headings", height=6, selectmode="extended"
        )
        for key, title, width in _COLUMNS:
            app.table.heading(key, text=title)
            app.table.column(key, width=width, anchor="center")
        for category, colour in theme.CATEGORY_HEX.items():
            app.table.tag_configure(category, foreground=colour)
        app.table.tag_configure("far", foreground=theme.LINE)
        app.table.pack(side="left", fill="x", expand=True, padx=1, pady=(0, 1))
        app.table.bind("<<TreeviewSelect>>", app._select_row)
        app.table.bind("<Double-1>", app._zoom_to_row)
