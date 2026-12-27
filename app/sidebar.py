"""A vertically scrollable sidebar: canvas + inner frame + scrollbar + mouse-wheel binding."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from app import theme


class ScrollableSidebar:
    """Pack `.outer` into the window; add child cards to `.inner`; scroll with the mouse wheel."""

    def __init__(self, parent: tk.Misc, width: int = 340) -> None:
        """Create the canvas, vertical scrollbar and inner frame of the given width."""
        self.outer = tk.Frame(parent, bg=theme.BG)
        self.outer.pack(side="left", fill="y", padx=(0, 16))
        self.canvas = tk.Canvas(self.outer, bg=theme.BG, highlightthickness=0, width=width)
        self.bar = ttk.Scrollbar(self.outer, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="y")
        self.bar.pack(side="right", fill="y")
        self.inner = tk.Frame(self.canvas, bg=theme.BG)
        self._window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw", width=width)
        self.inner.bind("<Configure>", self._sync_region)
        self.canvas.bind("<Configure>", self._fit_width)
        self.canvas.bind("<Enter>", self._wheel_on)
        self.canvas.bind("<Leave>", self._wheel_off)

    def _sync_region(self, _event: object = None) -> None:
        """Grow the scrollable region to fit the inner frame."""
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _fit_width(self, event: object) -> None:
        """Match the inner frame width to the canvas."""
        self.canvas.itemconfigure(self._window, width=int(getattr(event, "width", 340)))

    def _wheel_on(self, _event: object) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _wheel_off(self, _event: object) -> None:
        self.canvas.unbind_all("<MouseWheel>")

    def _on_wheel(self, event: object) -> None:
        """Scroll the sidebar by the wheel delta."""
        delta = int(getattr(event, "delta", 0)) // 120
        if delta:
            self.canvas.yview_scroll(-delta, "units")
