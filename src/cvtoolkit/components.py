"""Connected components behind one interface.

Two implementations give the same result: OpenCV's labelling (fast, default)
and the original 2024 depth-first search (kept to show the algorithm). The
tests check that both agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .original import find_connected_components


@dataclass(frozen=True)
class Component:
    """One white region: its bounding box and a mask cropped to that box."""

    x: int
    y: int
    mask: np.ndarray  # uint8, 0 or 255

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))


def label_components(
    binary: np.ndarray, min_area: int = 1, method: str = "opencv"
) -> list[Component]:
    """Split a binary image into 4-connected regions of at least ``min_area``."""
    binary = np.where(binary > 0, 255, 0).astype(np.uint8)
    if method == "dfs":
        return _with_dfs(binary, min_area)
    if method != "opencv":
        raise ValueError(f"unknown component method '{method}'")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    result = []
    for label in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[label])
        if area >= min_area:
            crop = labels[y : y + height, x : x + width] == label
            result.append(Component(x, y, crop.astype(np.uint8) * 255))
    return result


def _with_dfs(binary: np.ndarray, min_area: int) -> list[Component]:
    result = []
    for pixels in find_connected_components(binary):
        if len(pixels) < min_area:
            continue
        points = np.array(pixels)
        top, left = points.min(axis=0)
        height, width = points.max(axis=0) - (top, left) + 1
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[points[:, 0] - top, points[:, 1] - left] = 255
        result.append(Component(int(left), int(top), mask))
    return result
