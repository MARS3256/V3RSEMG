"""Per-model option submenus: one module per engine, loaded by name.

Each module exposes TITLE (str), OPTIONS (tuple[Option, ...]) and optional GATE (str, non-empty
when the engine is release-gated). The registry of engines and availability comes from
recon_server.registry so the app and the server can never disagree.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

from app.options import Option
from recon_server.registry import available


@dataclass(frozen=True)
class ModelMenu:
    """One engine: its display title, its option descriptors and an optional release-gate note."""

    name: str
    title: str
    options: tuple[Option, ...]
    gate: str = ""


def engine_rows() -> tuple[dict[str, object], ...]:
    """Return the dropdown rows (name, label, released, gate) from the server registry."""
    return available()


def load_model_menu(name: str) -> ModelMenu:
    """Return the ModelMenu for a registry engine name (empty options when gated)."""
    module = importlib.import_module(f"app.model_options.{name}")
    return ModelMenu(
        name=name,
        title=str(getattr(module, "TITLE", name)),
        options=tuple(getattr(module, "OPTIONS", ())),
        gate=str(getattr(module, "GATE", "")),
    )
