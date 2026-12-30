"""Clothing-colour signature of a detection, used to keep different people apart while tracking.

A 20-bin histogram of the box centre (4 grey levels, 8 hues x dark/bright), square-rooted so that a dot
product compares two signatures (1 = same colours). This is colour only: it does NOT identify anyone.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

_INSET = 0.12  # ignore this much of each box side (background and neighbours)
_GREY_SATURATION = 60


def signature(image: NDArray[np.uint8], box: tuple[float, float, float, float]) -> tuple[float, ...]:
    """Return the colour signature of a box in a BGR image; empty when the box has no pixels."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * _INSET, (y1 - y0) * _INSET
    crop = image[int(max(y0 + dy, 0)) : int(max(y1 - dy, 0)), int(max(x0 + dx, 0)) : int(max(x1 - dx, 0))]
    if crop.size == 0:
        return ()
    hue, saturation, value = (c.ravel().astype(np.int64) for c in cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)))
    grey = np.minimum(value // 64, 3)
    colour = 4 + np.minimum((hue / 22.5).astype(np.int64), 7) * 2 + (value > 110)
    counts = np.bincount(np.where(saturation < _GREY_SATURATION, grey, colour), minlength=20)
    return tuple(float(v) for v in np.sqrt(counts / counts.sum()))
