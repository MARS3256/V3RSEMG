"""Declarative option schema + widget renderer shared by the per-model submenus.

Each model submenu file exposes a tuple of Option descriptors; the renderer turns them into
labelled rows and collects typed worker-setting overrides (int/float are validated by the
worker's settings registry, so they must be real numbers, never strings).
"""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

from app import theme


@dataclass(frozen=True)
class Option:
    """One worker-setting control: a label, a widget kind and its allowed values/range."""

    key: str
    label: str
    kind: str = "text"  # "choice" | "text" | "int" | "float"
    choices: tuple[tuple[str, str], ...] = ()
    default: object = ""
    unit: str = ""
    lo: float | None = None
    hi: float | None = None


class OptionPanel(tk.Frame):
    """Renders Option rows into a compact submenu and collects typed overrides."""

    def __init__(self, parent: tk.Misc, options: tuple[Option, ...], stored: dict[str, object]) -> None:
        """Build one row per Option, pre-filled from stored values or each Option's default."""
        super().__init__(parent, bg=theme.CARD)
        self.options = options
        self.vars: dict[str, tk.StringVar] = {}
        for option in options:
            row = tk.Frame(self, bg=theme.CARD)
            row.pack(fill="x", pady=(4, 0))
            theme.label(row, option.label, 9, theme.MUTED, bg=theme.CARD).pack(fill="x")
            value = stored.get(option.key, option.default)
            var = tk.StringVar(value="" if value is None else str(value))
            self.vars[option.key] = var
            self._widget(row, option, var)

    def _widget(self, row: tk.Frame, option: Option, var: tk.StringVar) -> None:
        """Add the control matching option.kind to row."""
        if option.kind == "choice":
            ttk.Combobox(row, textvariable=var, values=[code for code, _ in option.choices], state="readonly").pack(
                fill="x"
            )
        elif option.kind in ("int", "float"):
            box = tk.Frame(row, bg=theme.CARD)
            box.pack(fill="x")
            ttk.Spinbox(box, from_=option.lo or 0, to=option.hi or 1_000_000, textvariable=var, width=8).pack(
                side="left"
            )
            if option.unit:
                theme.label(box, f" {option.unit}", 9, theme.MUTED, bg=theme.CARD).pack(side="left")
        else:
            ttk.Entry(row, textvariable=var).pack(fill="x")

    def collect(self) -> dict[str, object]:
        """Return the typed override dict (empty fields are skipped, so worker defaults win)."""
        values: dict[str, object] = {}
        for option in self.options:
            raw = self.vars[option.key].get().strip()
            if raw == "":
                continue
            if option.kind == "int":
                values[option.key] = int(raw)
            elif option.kind == "float":
                values[option.key] = float(raw)
            else:
                values[option.key] = raw
        return values
