"""Fuse repeated 3D sightings of the same rescue target into one stable target id.

A person seen in five keyframes should be one marker, not five. Each frame's sightings are matched
one-to-one with the known targets of their category: first within the merge radius, then, for
things that move, within the reach of somebody seen moments ago. The rest are new targets. Two
boxes with the same label in one frame are two targets, so close people are not joined.
This module does NOT detect, localize or publish; it is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

MOVING = ("human", "animal", "vehicle", "boat")  # categories that may be followed as they move
MAX_GAP_S = 3.0  # follow a mover only this long after it was last seen
REACH_RATIO = 3.0  # without a metric scale: reach in merge radii
WALK_SPEED_M_S = 2.0  # with a metric scale: reach grows with the time since the last sighting


@dataclass(frozen=True)
class Sighting:
    """One detection placed in the output frame."""

    category: str
    label: str
    confidence: float
    x: float
    y: float
    z: float
    extent: float
    t_s: float
    frame_index: int
    snapshot: str


@dataclass(frozen=True)
class Target:
    """A fused rescue target: mean position of its sightings since it last moved (where it was last seen)."""

    target_id: int
    category: str
    label: str
    confidence: float
    x: float
    y: float
    z: float
    extent: float
    sightings: int
    first_t_s: float
    last_t_s: float
    snapshot: str
    weight: float


class TargetTracker:
    """Holds every target seen so far and merges new sightings into them."""

    def __init__(self, merge_radius: float, metric: bool = False) -> None:
        """Create an empty tracker; metric says that positions are in metres."""
        if merge_radius < 0.0:
            raise ValueError(f"merge_radius must be >= 0, got {merge_radius}")
        self.merge_radius, self.metric = merge_radius, metric
        self._targets: dict[int, Target] = {}
        self._next_id = 1

    def targets(self) -> list[Target]:
        """Return all targets ordered by id."""
        return [self._targets[key] for key in sorted(self._targets)]

    def add(self, sighting: Sighting) -> Target:
        """Return the target this single sighting created or updated."""
        return self.add_frame([sighting])[0]

    def add_frame(self, sightings: list[Sighting]) -> list[Target]:
        """Match all sightings of one frame together; return the target of each, in the same order."""
        known = dict(self._targets)
        chosen: dict[int, int] = {}  # sighting index -> target id
        for reach in (self._near, self._moved):
            pairs = [
                (distance, index, tid)
                for index, sighting in enumerate(sightings)
                for tid, target in known.items()
                if (distance := _distance(target, sighting)) <= reach(target, sighting)
            ]
            for _, index, tid in sorted(pairs):
                if index not in chosen and tid not in chosen.values():
                    chosen[index] = tid
        labels: dict[int, set[str]] = {}
        for index in sorted(range(len(sightings)), key=lambda i: (i not in chosen, i)):
            sighting = sightings[index]
            tid = chosen.get(index) or self._same_box(sighting, labels) or self._next_id
            old = self._targets.get(tid)
            self._targets[tid] = _merge(old, sighting, self.merge_radius) if old else _new(tid, sighting)
            self._next_id = max(self._next_id, tid + 1)
            labels.setdefault(tid, set()).add(sighting.label)
            chosen[index] = tid
        return [self._targets[chosen[index]] for index in range(len(sightings))]

    def _near(self, target: Target, sighting: Sighting) -> float:
        """The merge radius (same place, any time)."""
        return self.merge_radius if target.category == sighting.category else -1.0

    def _moved(self, target: Target, sighting: Sighting) -> float:
        """How far a mover seen moments ago may have gone; -1 when the target cannot be followed."""
        gap = abs(sighting.t_s - target.last_t_s)
        if target.category != sighting.category or target.category not in MOVING or not 0.0 < gap <= MAX_GAP_S:
            return -1.0
        return self.merge_radius + WALK_SPEED_M_S * gap if self.metric else REACH_RATIO * self.merge_radius

    def _same_box(self, sighting: Sighting, labels: dict[int, set[str]]) -> int | None:
        """A target already seen in this frame under another label at the same place ('child' on 'person')."""
        for tid, seen in labels.items():
            target = self._targets[tid]
            if sighting.label not in seen and _distance(target, sighting) <= self._near(target, sighting):
                return tid
        return None


def _distance(target: Target, sighting: Sighting) -> float:
    """Horizontal distance between a target and a sighting."""
    return float(np.hypot(target.x - sighting.x, target.y - sighting.y))


def _new(target_id: int, s: Sighting) -> Target:
    """Return a new target from its first sighting."""
    return Target(target_id, s.category, s.label, s.confidence, s.x, s.y, s.z, s.extent, 1, s.t_s, s.t_s,
                  s.snapshot, s.confidence)  # fmt: skip


def _merge(target: Target, sighting: Sighting, radius: float) -> Target:
    """Return target with one more sighting: a running mean, or the new place once it has moved away."""
    if _distance(target, sighting) > radius:
        target = replace(target, weight=0.0)  # moved: keep the id, forget the old position
    weight = max(sighting.confidence, 1e-6)
    total = target.weight + weight
    stronger = sighting.confidence > target.confidence
    return replace(
        target,
        x=(target.x * target.weight + sighting.x * weight) / total,
        y=(target.y * target.weight + sighting.y * weight) / total,
        z=(target.z * target.weight + sighting.z * weight) / total,
        extent=(target.extent * target.weight + sighting.extent * weight) / total,
        confidence=max(target.confidence, sighting.confidence),
        label=sighting.label if stronger else target.label,
        snapshot=sighting.snapshot if stronger else target.snapshot,
        sightings=target.sightings + 1,
        first_t_s=min(target.first_t_s, sighting.t_s),
        last_t_s=max(target.last_t_s, sighting.t_s),
        weight=total,
    )
