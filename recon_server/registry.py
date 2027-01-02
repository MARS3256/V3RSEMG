"""The engine dropdown: one row per model name -> runner factory, default checkpoint, release gate.

server.make_runner and the worker's engine labels read from here, so adding a model is one row.
A gated entry raises a clear RunnerError instead of silently skipping.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from recon_server.errors import RunnerError
from recon_server.release_gate import gate_error


@dataclass(frozen=True)
class EngineArgs:
    device: str
    checkpoint: str
    image_size: int
    steps: int
    preset: str


@dataclass(frozen=True)
class EngineSpec:
    """One dropdown entry: its label, default weights, factory and optional release gate."""

    name: str
    label: str
    checkpoint: str
    build: Callable[[EngineArgs], object] | None
    gate: str = ""


def _build_solv3r(args: EngineArgs) -> object:
    from recon_server.solv3r_runner import Solv3RRunner

    return Solv3RRunner(args.device, args.checkpoint, args.image_size, args.preset)


def _build_dvlt(args: EngineArgs) -> object:
    from recon_server.dvlt_runner import DvltRunner

    return DvltRunner(args.device, args.checkpoint, args.image_size, args.steps)


def _build_memor(args: EngineArgs) -> object:
    from recon_server.memor_runner import MemorRunner

    return MemorRunner(args.device, args.checkpoint, args.image_size, args.preset)


def _build_loft(args: EngineArgs) -> object:
    from recon_server.loft_runner import LoftRunner

    return LoftRunner(args.device, args.checkpoint, args.image_size, args.preset)


_ENGINES: tuple[EngineSpec, ...] = (
    EngineSpec("solv3r", "Solv3R", "jgkwak/solv3r", _build_solv3r),
    EngineSpec("dvlt", "Deja View", "nvidia/dvlt", _build_dvlt),
    EngineSpec("solv3r_points", "Solv3R points", "jgkwak/solv3r", _build_solv3r),
    EngineSpec("loft", "LoFT", "HorizonRobotics/LoFT", _build_loft),
    EngineSpec("memor", "Memor (cloud)", "facebook/memor", _build_memor),
    EngineSpec(
        "worldmirror3",
        "WorldMirror 3",
        "",
        None,
        "code and weights not yet released (see github.com/Wang-pengfei/WorldMirror-3)",
    ),
    EngineSpec(
        "delta3r",
        "Delta3R",
        "",
        None,
        "model not yet available (see github.com/Wang-pengfei/WorldMirror-3)",
    ),
    EngineSpec(
        "tmr3dgs",
        "ReMemSplat TMR-3DGS",
        "honggyuAn/ReMemSplat",
        None,
        "weights CC BY-NC 4.0 (non-commercial); code Apache-2.0 released 2026-12",
    ),
)


def names() -> tuple[str, ...]:
    """Return every dropdown engine key."""
    return tuple(spec.name for spec in _ENGINES)


def labels() -> dict[str, str]:
    """Return engine key -> human label."""
    return {spec.name: spec.label for spec in _ENGINES}


def default_checkpoint(name: str) -> str:
    """Return the default checkpoint for an engine (raises RunnerError when unknown)."""
    return _spec(name).checkpoint


def available() -> tuple[dict[str, object], ...]:
    """Return dropdown rows: name, label, default checkpoint, released flag, gate reason."""
    return tuple(
        {
            "name": spec.name,
            "label": spec.label,
            "checkpoint": spec.checkpoint,
            "released": spec.build is not None,
            "gate": spec.gate,
        }
        for spec in _ENGINES
    )


def build(name: str, args: EngineArgs) -> object:
    """Build the runner for `name`, raising RunnerError for gated or unknown engines."""
    spec = _spec(name)
    if spec.build is None:
        raise gate_error(spec.name, spec.gate)
    return spec.build(args)


def _spec(name: str) -> EngineSpec:
    for spec in _ENGINES:
        if spec.name == name:
            return spec
    raise RunnerError(f"unknown 3D engine {name!r}; available: {', '.join(names())}")
