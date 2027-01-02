"""Left-panel Options section: per-model option controls rendered by app.options.OptionPanel."""

from __future__ import annotations

import tkinter as tk
from typing import TYPE_CHECKING

from app.theme import CARD

if TYPE_CHECKING:
    from app.core.app import V3RApp
    from app.options import OptionPanel


class OptionsPanel:
    """Hosts the OptionPanel for the currently selected engine (step 4 of the left sidebar)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Create an empty options card body inside *parent*; *app* fills it on model change."""
        self.app = app
        body = tk.Frame(parent, bg=CARD)
        body.pack(fill="x")
        self.app.model_options_frame = body
        self.app.model_panel = None

    def clear(self) -> None:
        """Remove every option widget from the frame."""
        app = self.app
        for child in app.model_options_frame.winfo_children():
            child.destroy()
        app.model_panel = None

    def set_panel(self, panel: OptionPanel) -> None:
        """Place a built OptionPanel into the options frame."""
        self.clear()
        self.app.model_panel = panel
        panel.pack(fill="x")
