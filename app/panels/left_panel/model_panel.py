"""Left-panel Model section: engine dropdown, release gate and the options sub-panel."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from app import theme
from app.theme import CARD

if TYPE_CHECKING:
    from app.core.app import V3RApp


class ModelPanel:
    """Model dropdown + release gate (step 3 of the left sidebar)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Build the model card body inside *parent*; *app* supplies _model_changed."""
        self.app = app
        self._build_model(parent)

    def _build_model(self, parent: tk.Frame) -> None:
        from app.model_options import engine_rows

        rows = engine_rows()
        self.app.model_labels = {str(row["label"]): str(row["name"]) for row in rows}
        current = next((name for name, key in self.app.model_labels.items() if key == self.app.settings.model), "")
        self.app.model_var = tk.StringVar(value=current or next(iter(self.app.model_labels)))
        ttk.Combobox(
            parent, textvariable=self.app.model_var, values=list(self.app.model_labels), state="readonly"
        ).pack(fill="x", pady=(2, 4))
        self.app.model_gate = tk.Label(
            parent, text="", bg=CARD, fg=theme.WARN, font=(theme.FONT, 8), anchor="w", justify="left"
        )
        self.app.model_gate.pack(fill="x")
        self.app.model_options_frame = tk.Frame(parent, bg=CARD)
        self.app.model_options_frame.pack(fill="x")
        self.app.model_panel = None
        self.app.model_var.trace_add("write", lambda *_: self.app._model_changed())
        self.app._model_changed()
