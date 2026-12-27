"""Right side panels for the V3R desktop app."""

from __future__ import annotations

import tkinter as tk
from typing import TYPE_CHECKING

from app import theme
from app.panels.right_panel.map_panel import MapPanel
from app.panels.right_panel.table_panel import TablePanel
from app.theme import BG, CARD
from app.widgets.stat_tile import StatTile

if TYPE_CHECKING:
    from app.core.app import V3RApp


class RightPanel:
    """The right column: stat tiles, the map notebook and the target table."""

    def __init__(self, app: V3RApp, main: tk.Frame) -> None:
        """Build the tiles, map and table inside *main*; *app* supplies state and callbacks."""
        self.app = app
        self._build_tiles(main)
        self.map_panel = MapPanel(app, tk.Frame(main, bg=CARD, highlightthickness=1, highlightbackground=theme.LINE))
        self.table_panel = TablePanel(
            app, tk.Frame(main, bg=CARD, highlightthickness=1, highlightbackground=theme.LINE)
        )

    def _build_tiles(self, main: tk.Frame) -> None:
        app = self.app
        tiles = tk.Frame(main, bg=BG)
        tiles.pack(fill="x", pady=(0, 10))
        app.tiles = {
            "frames": StatTile(tiles, "Frames read"),
            "keyframes": StatTile(tiles, "Keyframes"),
            "windows": StatTile(tiles, "3D windows"),
            "human": StatTile(tiles, "Humans", theme.CATEGORY_HEX["human"]),
            "animal": StatTile(tiles, "Animals", theme.CATEGORY_HEX["animal"]),
            "other": StatTile(tiles, "Other targets"),
        }
        for index, tile in enumerate(app.tiles.values()):
            tile.pack(side="left", fill="x", expand=True, padx=(0 if index == 0 else 8, 0))
