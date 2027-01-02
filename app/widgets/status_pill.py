"""Reusable Tk widget: a coloured dot + state text; the dot pulses while the run is active."""

from __future__ import annotations

import tkinter as tk

from app.theme import CARD, LINE, MUTED, TEXT, label


class StatusPill(tk.Frame):
    """A coloured dot + state text; the dot pulses while the run is active."""

    def __init__(self, parent: tk.Misc) -> None:
        """Create the pill in the idle state."""
        super().__init__(parent, bg=CARD, padx=12, pady=6, highlightthickness=1, highlightbackground=LINE)
        self.dot = tk.Frame(self, bg=MUTED, width=11, height=11)
        self.dot.pack(side="left")
        self.text = label(self, "IDLE", 10, TEXT, True, bg=CARD)
        self.text.pack(side="left", padx=(6, 0))
        self.state, self._bright = "idle", True
        self.after(500, self._pulse)

    def set(self, state: str) -> None:
        """Show a new state."""
        from app.theme import STATE_COLOURS

        self.state = state
        self.text.configure(text=state.replace("_", " ").upper())
        self.dot.configure(bg=STATE_COLOURS.get(state, MUTED))

    def _pulse(self) -> None:
        from app.theme import STATE_COLOURS

        active = self.state in ("starting", "loading_model", "anchoring", "mapping", "meshing", "stopping")
        self._bright = not self._bright if active else True
        self.dot.configure(bg=STATE_COLOURS.get(self.state, MUTED) if self._bright else CARD)
        self.after(500, self._pulse)
