"""Left-panel Output section: output kind and 3D viewer choice (step 5 of the left sidebar)."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from app.outputs import OUTPUTS, VIEWERS
from app.theme import CARD, MUTED, label

if TYPE_CHECKING:
    from app.core.app import V3RApp


class OutputPanel:
    """Output dropdown + 3D viewer segmented control (last card of the left sidebar)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Build the outputs card body inside *parent*."""
        self.app = app
        self._build_outputs(parent)

    def _build_outputs(self, parent: tk.Frame) -> None:
        self.app.output_labels = {choice.label: choice.key for choice in OUTPUTS}
        current = next((choice for choice in OUTPUTS if choice.key == self.app.settings.output), OUTPUTS[0])
        self.app.output_var = tk.StringVar(value=current.label)
        ttk.Combobox(
            parent, textvariable=self.app.output_var, values=list(self.app.output_labels), state="readonly"
        ).pack(fill="x", pady=(2, 4))
        label(parent, "3D viewer", 9, MUTED, bg=CARD).pack(fill="x")
        self.app.viewer_var = tk.StringVar(value=self.app.settings.viewer)
        from app.theme import Segmented

        Segmented(parent, self.app.viewer_var, list(VIEWERS)).pack(fill="x", pady=(2, 0))
