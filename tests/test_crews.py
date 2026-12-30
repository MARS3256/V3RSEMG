"""People per boat: core/crews.py on made-up rafts and on the real river.mp4 detections."""

from __future__ import annotations

import json
from pathlib import Path

from core.crews import Seen, count_people


def _raft(t: float, x: float, people: int, first_id: int, width: float = 600.0) -> list[Seen]:
    """A raft at x with people in a row; ids change every look, as they do in 3D for moving rafts."""
    seat = width / 8
    crew = [Seen(t, "human", 0.5, (x + i * seat, 440.0, x + (i + 0.8) * seat, 560.0), str(first_id + i))
            for i in range(people)]  # fmt: skip
    return [Seen(t, "boat", 0.9, (x, 500.0, x + width, 650.0)), *crew]


def test_moving_raft_is_counted_once_whatever_the_ids() -> None:
    rows = [r for k in range(10) for r in _raft(float(k), 100.0 + 150.0 * k, 6, 1 + 10 * k)]
    count = count_people(rows)
    assert [c.people for c in count.crews] == [6] and count.total == 6 and not count.alone


def test_two_rafts_and_one_odd_look() -> None:
    rows = [r for k in range(6) for r in (*_raft(float(k), 100.0, 5 + (k == 3), 1), *_raft(float(k), 2000.0, 3, 50))]
    assert [c.people for c in count_people(rows).crews] == [5, 3]  # the 6 seen in one look only is not kept


def test_boat_without_people_is_not_a_crew_and_people_ashore_count_once() -> None:
    rows = [Seen(float(k), "boat", 0.5, (100.0, 100.0, 300.0, 200.0)) for k in range(5)]
    rows += [Seen(float(k), "human", 0.5, (900.0, 700.0, 940.0, 800.0), "1" if k < 3 else "2") for k in range(5)]
    count = count_people(rows)
    assert count.crews == () and count.boats_unmanned == 1
    assert count.alone == (("1", "2"),)  # one box, two ids that were never seen together


def test_two_people_seen_together_stay_two() -> None:
    rows = [Seen(float(k), "human", 0.5, (900.0 + d, 700.0, 940.0 + d, 800.0), i) for k in range(4)
            for d, i in ((0.0, "1"), (60.0, "2"))]  # fmt: skip
    assert count_people(rows).alone == (("1",), ("2",))


def test_flat_weak_shape_is_only_possible() -> None:
    rows = [Seen(float(k), "human", 0.4, (100.0, 100.0, 300.0, 180.0), "7") for k in range(4)]
    count = count_people(rows)
    assert count.alone == () and count.possible == (("7",),)  # a rock or somebody lying down: not hidden


def test_real_river_video() -> None:
    """river.mp4, 4 looks/s: 86 ids in 3D. By eye: 7 on the near raft, 2 people on the bank."""
    data = json.loads((Path(__file__).parent / "fakes" / "river_boxes.json").read_text("utf-8"))
    names = {"h": "human", "b": "boat"}
    count = count_people(Seen(t, names[c], conf, (x0, y0, x1, y1), tid) for t, c, conf, x0, y0, x1, y1, tid in data)
    assert count.crews[0].people == 7 and not count.crews[0].far
    assert len(count.crews) == 3 and all(c.far for c in count.crews[1:])
    assert ("3", "75") in count.alone and ("9", "74") in count.alone
    assert count.total == 17
