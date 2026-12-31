"""Hough transform for straight lines.

Written new for this edition from the line equation

    rho = x * cos(theta) + y * sin(theta)

Every edge pixel votes for all lines through it; real lines collect many votes
in one accumulator cell. Voting is done with whole arrays, one angle at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HoughSpace:
    votes: np.ndarray  # shape (rho cells, theta cells)
    thetas: np.ndarray  # radians, 0 <= theta < pi
    rhos: np.ndarray  # pixels, negative to positive


@dataclass(frozen=True)
class Line:
    rho: float
    theta: float  # radians
    votes: int


def hough_transform(edges: np.ndarray, theta_step: float = 1.0) -> HoughSpace:
    """Vote for lines through the non-zero pixels of a 2-D edge image."""
    if edges.ndim != 2 or edges.size == 0:
        raise ValueError("edges must be a non-empty 2-D image")
    if not 0 < theta_step <= 90:
        raise ValueError("theta_step must be in (0, 90] degrees")
    height, width = edges.shape
    thetas = np.deg2rad(np.arange(0.0, 180.0, theta_step))
    reach = int(np.ceil(np.hypot(height - 1, width - 1))) + 1
    cells = 2 * reach + 1
    votes = np.zeros((cells, len(thetas)), dtype=np.int32)
    ys, xs = np.nonzero(edges)
    for column, theta in enumerate(thetas):
        rho = np.rint(xs * np.cos(theta) + ys * np.sin(theta)).astype(np.int64)
        votes[:, column] = np.bincount(rho + reach, minlength=cells)
    return HoughSpace(votes, thetas, np.arange(-reach, reach + 1, dtype=np.float64))


def strongest_lines(
    space: HoughSpace,
    max_lines: int,
    min_votes: int,
    rho_window: float = 6.0,
    theta_window: float = 5.0,
) -> list[Line]:
    """Pick peaks strongest first, clearing the neighbourhood of each one.

    ``theta_window`` is in degrees. The neighbourhood wraps: the line
    (rho, theta) and the line (-rho, theta + 180 degrees) are the same line.
    """
    remaining = space.votes.copy()
    degrees = np.rad2deg(space.thetas)
    lines: list[Line] = []
    while len(lines) < max_lines:
        row, column = np.unravel_index(int(np.argmax(remaining)), remaining.shape)
        votes = int(remaining[row, column])
        if votes < max(min_votes, 1):
            break
        rho, theta = float(space.rhos[row]), float(space.thetas[column])
        lines.append(Line(rho, theta, votes))
        gap = np.abs(degrees - degrees[column])
        same_side = gap <= theta_window
        wrapped = 180.0 - gap <= theta_window
        near = np.abs(space.rhos - rho) <= rho_window
        mirrored = np.abs(space.rhos + rho) <= rho_window
        remaining[np.ix_(near, same_side)] = 0
        remaining[np.ix_(mirrored, wrapped)] = 0
    return lines
