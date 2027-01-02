"""Left sidebar: scrollable stack of Input, Start RECON, Device (incl. Cloud), Model (+ options), Output cards."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from app import theme
from app.devices import device_row, scan_devices
from app.panels.left_panel.input_panel import InputPanel
from app.panels.left_panel.model_panel import ModelPanel
from app.panels.left_panel.output_panel import OutputPanel
from app.sidebar import ScrollableSidebar
from app.theme import BG, CARD, MUTED, FlatButton, card, label

if TYPE_CHECKING:
    from app.core.app import V3RApp


class LeftPanel:
    """The scrollable left sidebar of the V3R window."""

    def __init__(self, app: V3RApp, body: tk.Frame) -> None:
        """Build the whole left sidebar inside *body*; *app* supplies all handlers/state."""
        self.app = app
        self.scroll = self._build_sidebar(body)
        inner = self.scroll.inner
        self._build_input(inner)
        self._build_start_button(inner)
        self._build_device(inner)
        self._build_model(inner)
        self._build_outputs(inner)
        self._build_footer(inner)

    # ---------- container ----------
    def _build_sidebar(self, body: tk.Frame) -> ScrollableSidebar:
        return ScrollableSidebar(body)

    # ---------- input ----------
    def _build_input(self, inner: tk.Frame) -> None:
        self.input_panel = InputPanel(self.app, card(inner, "1", "Input"))

    # ---------- start recon button (right after input) ----------
    def _build_start_button(self, inner: tk.Frame) -> None:
        app = self.app
        app.start_button = FlatButton(
            inner,
            app._START,
            app.toggle,
            app._GRAY,
            app._GRAY_HOVER,
            size=13,
            bold=True,
            pady=9,
        )
        app.start_button.pack(fill="x", pady=(0, 8))
        app._refresh_start_button()

    # ---------- device ----------
    def _build_device(self, inner: tk.Frame) -> None:
        app = self.app
        app.devices = scan_devices()
        app.device_rows = [device_row(d) for d in app.devices]
        current = next((d for d in app.devices if d.key == app.settings.device), app.devices[0])
        app.device_var = tk.StringVar(value=device_row(current))
        ttk.Combobox(inner, textvariable=app.device_var, values=app.device_rows, state="readonly").pack(
            fill="x", pady=(2, 4)
        )
        app.device_note = tk.Label(inner, text="", bg=CARD, fg=MUTED, font=(theme.FONT, 8), anchor="w", justify="left")
        app.device_note.pack(fill="x")
        app.cloud_panel = tk.Frame(inner, bg=CARD)
        app.cloud_panel.pack(fill="x", pady=(4, 0), after=app.device_note)  # fixed position right under Device
        app.cloud_panel.pack_forget()  # shown only when device == cloud
        app.cloud_url_var = tk.StringVar(value=app.settings.cloud_url)
        app.cloud_token_var = tk.StringVar(value=app.settings.cloud_token)
        app.cloud_model_var = tk.StringVar(value=app.settings.cloud_model)
        app.cloud_status_var = tk.StringVar(value="")
        label(app.cloud_panel, "Cloud URL", 9, MUTED, bg=CARD).pack(fill="x")
        ttk.Entry(app.cloud_panel, textvariable=app.cloud_url_var).pack(fill="x", pady=(2, 4))
        trow = tk.Frame(app.cloud_panel, bg=CARD)
        trow.pack(fill="x", pady=(0, 4))
        ttk.Entry(trow, textvariable=app.cloud_token_var, show="*", width=26).pack(side="left")
        ttk.Label(trow, text="model", font=("Segoe UI", 8)).pack(side="left", padx=(8, 2))
        ttk.Combobox(
            trow, textvariable=app.cloud_model_var, values=("solv3r", "memor"), width=9, state="readonly"
        ).pack(side="left")
        FlatButton(app.cloud_panel, "Test connection", app._test_cloud, theme.RAISED, theme.RAISED_HOVER, pady=3).pack(
            fill="x", pady=(4, 0)
        )
        app.cloud_status = tk.Label(app.cloud_panel, textvariable=app.cloud_status_var, font=("Segoe UI", 8), bg=CARD)
        app.cloud_status.pack(fill="x", pady=(4, 0))
        app._cloud_status_colour(theme.MUTED)
        app.device_var.trace_add("write", lambda *_: app._device_changed())
        app._device_changed()

    # ---------- model ----------
    def _build_model(self, inner: tk.Frame) -> None:
        self.model_panel = ModelPanel(self.app, card(inner, "2", "Model"))

    # ---------- output ----------
    def _build_outputs(self, inner: tk.Frame) -> None:
        self.output_panel = OutputPanel(self.app, card(inner, "4", "Output"))

    # ---------- footer ----------
    def _build_footer(self, inner: tk.Frame) -> None:
        app = self.app
        FlatButton(
            inner,
            "Open in Blender  (3D view)",
            app.open_blender,
            theme.ACCENT_DEEP,
            theme.ACCENT_HOVER,
            bold=True,
            pady=8,
        ).pack(fill="x", pady=(0, 6))
        row = tk.Frame(inner, bg=BG)
        row.pack(fill="x", pady=(0, 10))
        FlatButton(row, "Results", app.open_folder, pady=6).pack(side="left", fill="x", expand=True)
        FlatButton(row, "Build mesh", app.build_mesh, pady=6).pack(side="left", fill="x", expand=True, padx=(6, 0))
        FlatButton(row, "Find Blender", app.choose_blender, pady=6).pack(
            side="left", fill="x", expand=True, padx=(6, 0)
        )
