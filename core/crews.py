"""Count people per boat, and once each outside boats, from the boxes of a whole run.

People in a moving raft sit close, dress alike and move with it, so following each of them in 3D gives
one person many ids. A raft is large and easy to follow in the image: it is followed instead, and its
crew is the most people seen on it at one moment. This module does NOT detect, localize or write files.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from core.boxes import Box, area, centre, jump, overlap
from core.targets import CONFIRM_CONFIDENCE, CONFIRM_SIGHTINGS

MAX_GAP_S = 3.0  # a box is followed over at most this long without being seen
JUMP_RATIO = 0.6  # farthest move between two looks, in box widths, after removing its steady motion
CREWED_SHARE = 0.25  # people on it in fewer looks than this: not a crewed boat (a rock called "boat")
FAR_WIDTH = 0.1  # a boat narrower than this share of the picture: its people are too small to count well


@dataclass(frozen=True)
class Seen:
    """One detection of a run: when, what, how sure, where in the picture, and its 3D target id ('' = none)."""

    t_s: float
    category: str
    confidence: float
    box: Box
    target_id: str = ""


@dataclass
class Track:
    """One thing followed through the picture."""

    box: Box
    t_s: float
    speed: tuple[float, float] = (0.0, 0.0)
    ids: Counter[str] = field(default_factory=Counter)
    looks: int = 1
    crew: list[int] = field(default_factory=list)  # people on it, per look
    widest: float = 0.0

    def at(self, t_s: float) -> Box:
        """Where it should be at a time, if it keeps its speed."""
        dx, dy = (v * (t_s - self.t_s) for v in self.speed)
        return (self.box[0] + dx, self.box[1] + dy, self.box[2] + dx, self.box[3] + dy)

    @property
    def people(self) -> int:
        """Most people on it at one moment, reached in at least two looks (one odd look does not count)."""
        manned = sorted((n for n in self.crew if n), reverse=True)
        if len(manned) < max(CREWED_SHARE * len(self.crew), 1):
            return 0
        return manned[1] if len(manned) > 1 else manned[0]


@dataclass(frozen=True)
class Crew:
    """A boat with people on it; far = too small in the picture for a full count."""

    people: int
    first_box: Box
    far: bool


@dataclass(frozen=True)
class PeopleCount:
    """People of a run: crews (left to right), and groups of 3D ids that are one person each."""

    crews: tuple[Crew, ...]
    alone: tuple[tuple[str, ...], ...]
    possible: tuple[tuple[str, ...], ...]
    boats_unmanned: int

    @property
    def total(self) -> int:
        """People on boats plus confirmed people outside boats."""
        return sum(c.people for c in self.crews) + len(self.alone)


def count_people(rows: Iterable[Seen]) -> PeopleCount:
    """Return the people of a run, counted per boat and once each outside boats."""
    frames: dict[float, list[Seen]] = {}
    for row in rows:
        frames.setdefault(row.t_s, []).append(row)
    picture = max((r.box[2] for f in frames.values() for r in f), default=1.0)
    boats: list[Track] = []
    walkers: list[Track] = []
    outside: list[Seen] = []
    aboard: Counter[str] = Counter()
    for t_s in sorted(frames):
        hulls = _one_box_each([r for r in frames[t_s] if r.category == "boat"], 0.6)
        people = _one_box_each([r for r in frames[t_s] if r.category == "human"], 0.75)
        _follow(boats, hulls, t_s)
        live = [b for b in boats if t_s - b.t_s <= MAX_GAP_S]
        on = [_boat_of(p.box, live, t_s) for p in people]
        for boat in live:
            boat.crew.append(sum(b is boat for b in on))
        aboard.update(p.target_id for p, b in zip(people, on, strict=True) if b is not None)
        off = [p for p, b in zip(people, on, strict=True) if b is None]
        outside += off
        _follow(walkers, off, t_s)
    manned = sorted((b for b in boats if b.people), key=lambda b: b.box[0])
    crews = tuple(Crew(b.people, b.box, b.widest < FAR_WIDTH * picture) for b in manned)
    alone, possible = _alone(outside, walkers, aboard)
    unmanned = sum(1 for b in boats if not b.people and b.looks >= CONFIRM_SIGHTINGS)
    return PeopleCount(crews, alone, possible, unmanned)


def _alone(outside: list[Seen], walkers: list[Track], aboard: Counter[str]) -> tuple[tuple, tuple]:
    """Group the 3D ids outside boats into people: (confirmed, possible).

    Ids join when one box, followed through the picture, had both and they were never seen together.
    """
    seen: dict[str, list[Seen]] = {}
    for row in outside:
        if row.target_id:
            seen.setdefault(row.target_id, []).append(row)
    seen = {tid: found for tid, found in seen.items() if len(found) > aboard[tid]}  # mostly outside boats
    group = {tid: {tid} for tid in seen}
    for walker in walkers:
        ids = [tid for tid in walker.ids if tid in seen]
        for a, b in zip(ids, ids[1:], strict=False):
            times = [{r.t_s for tid in group[k] for r in seen[tid]} for k in (a, b)]
            if group[a] is not group[b] and not times[0] & times[1]:
                group[a] |= group[b]
                for tid in group[b]:
                    group[tid] = group[a]
    confirmed: list[tuple[str, ...]] = []
    possible: list[tuple[str, ...]] = []
    for members in {id(g): g for g in group.values()}.values():
        found = [row for tid in members for row in seen[tid]]
        best = max(row.confidence for row in found)
        upright = sum(r.box[3] - r.box[1] >= r.box[2] - r.box[0] for r in found)
        sure = best >= CONFIRM_CONFIDENCE or upright >= CONFIRM_SIGHTINGS
        (confirmed if sure else possible).append(tuple(sorted(members, key=int)))
    return tuple(sorted(confirmed, key=_first)), tuple(sorted(possible, key=_first))


def _first(ids: tuple[str, ...]) -> int:
    """Sort key: the lowest id of a group."""
    return int(ids[0])


def _follow(tracks: list[Track], found: list[Seen], t_s: float) -> None:
    """Match this look's boxes one-to-one with the tracks, nearest first; the rest start new tracks."""
    live = [t for t in tracks if 0.0 < t_s - t.t_s <= MAX_GAP_S]
    pairs = sorted(
        (move, i, j) for i, row in enumerate(found) for j, t in enumerate(live)
        if (move := jump(t.at(t_s), row.box)) < JUMP_RATIO
    )  # fmt: skip
    used: dict[int, int] = {}
    for _, i, j in pairs:
        if i not in used and j not in used.values():
            used[i] = j
    for i, row in enumerate(found):
        if i in used:
            track = live[used[i]]
            old, gap = centre(track.box), t_s - track.t_s
            new = [(c - o) / gap for c, o in zip(centre(row.box), old, strict=True)]
            track.speed = (0.7 * track.speed[0] + 0.3 * new[0], 0.7 * track.speed[1] + 0.3 * new[1])
            track.box, track.t_s, track.looks = row.box, t_s, track.looks + 1
        else:
            track = Track(row.box, t_s)
            tracks.append(track)
        track.ids[row.target_id] += 1
        track.widest = max(track.widest, row.box[2] - row.box[0])


def _boat_of(person: Box, boats: list[Track], t_s: float) -> Track | None:
    """The boat this person is on: mostly inside its box, widened for paddlers and raised for heads."""
    best, share = None, 0.6
    for boat in boats:
        x0, y0, x1, y1 = boat.at(t_s)
        width, height = x1 - x0, y1 - y0
        room = (x0 - 0.3 * width, y0 - 1.2 * height, x1 + 0.3 * width, y1 + 0.1 * height)
        inside = overlap(person, room) / max(area(person), 1e-9)
        if inside >= share and person[3] > y0 - 0.3 * height and person[3] - person[1] < 3.0 * height:
            best, share = boat, inside
    return best


def _one_box_each(found: list[Seen], shared: float) -> list[Seen]:
    """Drop boxes that mostly lie inside a surer one (picture tiles see parts of the same thing)."""
    kept: list[Seen] = []
    for row in sorted(found, key=lambda r: -r.confidence):
        if all(overlap(row.box, k.box) < shared * min(area(row.box), area(k.box)) for k in kept):
            kept.append(row)
    return kept
