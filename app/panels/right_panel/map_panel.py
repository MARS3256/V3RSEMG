"""Right-panel Map section: live map notebook (LIVE MAP / 3D VIEW / CAMERA VIEW) with legend and controls."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import TYPE_CHECKING

from app import theme
from app.image_panel import ImagePanel
from app.map_view import MapView
from app.scene_view import SceneView
from app.theme import CARD, MUTED, FlatButton, label
from app.video_player import VideoPlayer

if TYPE_CHECKING:
    from app.core.app import V3RApp


class MapPanel:
    """The map notebook and its three tabs (live map, 3D scene, camera view)."""

    def __init__(self, app: V3RApp, parent: tk.Frame) -> None:
        """Build the notebook tabs inside *parent*; *app* supplies callbacks and state."""
        self.app = app
        self._build_map(parent)

    def _build_map(self, frame: tk.Frame) -> None:
        app = self.app
        frame.pack(fill="both", expand=True)
        app.tabs = ttk.Notebook(frame)
        app.tabs.pack(fill="both", expand=True)
        map_tab, camera_tab = tk.Frame(app.tabs, bg=CARD), tk.Frame(app.tabs, bg=CARD)
        scene_tab = tk.Frame(app.tabs, bg=CARD)
        app.tabs.add(map_tab, text="  LIVE MAP  ")
        app.tabs.add(scene_tab, text="  3D VIEW  ")
        app.tabs.add(camera_tab, text="  CAMERA VIEW  ")
        app.tabs.bind("<<NotebookTabChanged>>", lambda _e: app._scene_tab_shown())
        self._build_map_tab(map_tab)
        self._build_scene_tab(scene_tab)
        self._build_camera_tab(camera_tab)

    # ---------- live map tab ----------
    def _build_map_tab(self, map_tab: tk.Frame) -> None:
        app = self.app
        head = tk.Frame(map_tab, bg=CARD)
        head.pack(fill="x", padx=10, pady=(6, 4))
        app.map = MapView(map_tab, app._pick_target, app._map_point)
        app.map.keep = lambda pin: app.rescue.keep(app.live, pin)
        for text, command in (
            ("Fit", lambda: app.map.fit()),
            ("-", lambda: app.map.zoom_centre(0.8)),
            ("+", lambda: app.map.zoom_centre(1.25)),
            ("Base", lambda: app._point_mode("base")),
            ("Scale", lambda: app._point_mode("scale")),
        ):
            FlatButton(head, text, command, theme.RAISED, theme.RAISED_HOVER, bold=True, padx=8, pady=1).pack(
                side="left", padx=(0, 4)
            )
        label(head, " Range", 9, MUTED, bg=CARD).pack(side="left")
        app.range_var = tk.StringVar(value="0")
        spin = ttk.Spinbox(head, from_=0, to=5000, increment=10, textvariable=app.range_var, width=5)
        spin.pack(side="left", padx=(4, 0))
        spin.bind("<Return>", lambda _e: app._set_range())
        spin.bind("<FocusOut>", lambda _e: app._set_range())
        spin.config(command=app._set_range)
        label(head, "m", 9, MUTED, bg=CARD).pack(side="left", padx=(3, 0))
        app.legend = {}
        for name, colour in reversed(list(theme.CATEGORY_HEX.items())):
            chip = tk.Label(
                head,
                text=f"■ {name.capitalize()}",
                fg=colour,
                bg=CARD,
                cursor="hand2",
                font=(theme.FONT, 8, "bold"),
            )
            chip.pack(side="right", padx=(6, 0))
            chip.bind("<Button-1>", app._legend_handler(name))
            app.legend[name] = chip

    # ---------- 3D view tab ----------
    def _build_scene_tab(self, tab: tk.Frame) -> None:
        app = self.app
        head = tk.Frame(tab, bg=CARD)
        head.pack(fill="x", padx=10, pady=(6, 4))
        for text, command in (
            ("Points", lambda: app._scene_layer("points")),
            ("Mesh", lambda: app._scene_layer("mesh")),
            ("Reset view", lambda: app.scene.reset()),
            ("Open 3D viewer (browser)", app.open_viewer),
            ("Make 3D film", app.make_film),
        ):
            FlatButton(head, text, command, theme.RAISED, theme.RAISED_HOVER, bold=True, padx=8, pady=1).pack(
                side="left", padx=(0, 4)
            )
        label(head, "  drag = turn   Shift+drag = move   wheel = zoom", 8, MUTED, bg=CARD).pack(side="left")
        app.scene = SceneView(
            tab, "The dense Solv3R 3D scene appears here after a run with 'Solv3R + mesh'.", app._scene_pins
        )

    # ---------- camera view tab ----------
    def _build_camera_tab(self, camera_tab: tk.Frame) -> None:
        app = self.app
        player_head = tk.Frame(camera_tab, bg=CARD)
        player_head.pack(fill="x", padx=10, pady=(6, 4))
        app.camera = ImagePanel(
            camera_tab, "The latest video frame with detection boxes appears here during a run.", CARD
        )

        def button(parent: tk.Frame, text: str, command: Callable[[], None]) -> tk.Button:
            return FlatButton(parent, text, command, theme.RAISED, theme.RAISED_HOVER, bold=True, padx=10, pady=1)

        app.player = VideoPlayer(player_head, app.camera.label, app.camera.caption, button)
        app.player.play_command = app._play
