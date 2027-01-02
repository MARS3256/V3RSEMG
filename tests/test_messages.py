"""SplatMessage round-trip and message-registry registration (plan 9 messages)."""

from __future__ import annotations

from core.live_messages import _ALL_TYPES, MessageError, SplatMessage


def test_splat_message_round_trip() -> None:
    original = SplatMessage(
        window=7, ply="run_0001/splats/w_0007.ply", splat="run_0001/splats/w_0007.splat", count=12345, units="relative"
    )
    line = original.to_line()
    assert '"splats"' in line
    parsed = SplatMessage.from_line(line)
    assert parsed == original
    assert parsed.window == 7 and parsed.count == 12345 and parsed.units == "relative"


def test_splat_message_is_registered() -> None:
    assert any(cls.message_type == "splats" for cls in _ALL_TYPES)
    types = {cls.message_type for cls in _ALL_TYPES}
    assert len(types) == len(_ALL_TYPES)  # no duplicate type tags


def test_splat_message_rejects_wrong_type() -> None:
    line = '{"type": "cloud", "window": 1, "file": "x.npz"}'
    try:
        SplatMessage.from_line(line)
    except MessageError:
        pass
    else:
        raise AssertionError("accepted a cloud line as SplatMessage")
