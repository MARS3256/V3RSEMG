"""Small helpers for picture boxes (x0, y0, x1, y1). This module does NOT know what is in a box."""

from __future__ import annotations

Box = tuple[float, float, float, float]


def jump(expected: Box, box: Box) -> float:
    """Distance between two box centres in box widths; infinite when their sizes do not fit."""
    if not 0.25 < area(box) / max(area(expected), 1e-9) < 4.0:
        return float("inf")
    (ax, ay), (bx, by) = centre(expected), centre(box)
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5) / max(expected[2] - expected[0], box[2] - box[0], 1e-9)


def centre(b: Box) -> tuple[float, float]:
    """Middle of a box."""
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def area(b: Box) -> float:
    """Area of a box."""
    return max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)


def overlap(a: Box, b: Box) -> float:
    """Shared area of two boxes."""
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
