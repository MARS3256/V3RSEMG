"""Output choices (splats / mesh / point cloud) and viewer choices for the Outputs submenu."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutputChoice:
    """One output dropdown entry: its worker-setting overrides (splat mode and mesh switch)."""

    key: str
    label: str
    overrides: dict[str, str]


OUTPUTS: tuple[OutputChoice, ...] = (
    OutputChoice("splats", "Gaussian splats (PLY/.splat)", {"splat_mode": "gaussians", "build_mesh": "off"}),
    OutputChoice("mesh", "Textured mesh (GLB/PLY)", {"splat_mode": "gaussians", "build_mesh": "on"}),
    OutputChoice("points", "Point cloud (PLY)", {"splat_mode": "points", "build_mesh": "off"}),
)

VIEWERS: tuple[tuple[str, str], ...] = (("browser", "Browser"), ("brush", "Brush"), ("blender", "Blender"))


def output_overrides(key: str) -> dict[str, str]:
    """Return the worker-setting overrides for an output key (falls back to splats)."""
    for choice in OUTPUTS:
        if choice.key == key:
            return dict(choice.overrides)
    return dict(OUTPUTS[0].overrides)
