"""Reusable Tk widget: a big number with a small caption (stat tile)."""

from __future__ import annotations

import tkinter as tk

from app.theme import ACCENT, CARD, LINE, MUTED, TEXT, label


class StatTile(tk.Frame):
    """A big number with a small caption."""

    def __init__(self, parent: tk.Misc, caption: str, colour: str = TEXT) -> None:
        """Create the tile showing 0."""
        super().__init__(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE, padx=12, pady=7)
        tk.Frame(self, bg=colour if colour != TEXT else ACCENT, height=2, width=26).pack(anchor="w", pady=(0, 4))
        self.value = label(self, "0", 18, colour, True, bg=CARD)
        self.value.pack(anchor="w")
        label(self, caption.upper(), 8, MUTED, True, bg=CARD).pack(anchor="w")

    def set(self, value: object) -> None:
        """Show a new value."""
        self.value.configure(text=str(value))
