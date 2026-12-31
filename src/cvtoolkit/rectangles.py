"""Rectangle detection from straight lines.

The plan is the one of the original 2024 script: edges, Hough transform, peaks, then
corners where perpendicular lines cross. The corner formula is Tony Bajjali's
(see original/lines_2024.py), used here with sub-pixel results. New: strongest
peaks first, grouping of four lines into a rectangle, and a check that edges
really run along all four sides.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import RectangleConfig
from .hough import Line, hough_transform, strongest_lines
from .imageio import check_image


@dataclass(frozen=True)
class Rectangle:
    corners: tuple[tuple[float, float], ...]  # four points in drawing order
    support: float  # share of the outline backed by edge pixels

    @property
    def area(self) -> float:
        return abs(float(cv2.contourArea(np.array(self.corners, dtype=np.float32))))


def angle_between(first: float, second: float) -> float:
    """Smallest angle between two line directions, in degrees (0-90)."""
    difference = abs(math.degrees(first - second)) % 180.0
    return min(difference, 180.0 - difference)


def intersection(first: Line, second: Line) -> tuple[float, float]:
    """Solve the two line equations (Cramer's rule)."""
    a1, b1 = math.cos(first.theta), math.sin(first.theta)
    a2, b2 = math.cos(second.theta), math.sin(second.theta)
    determinant = a1 * b2 - a2 * b1
    if abs(determinant) < 1e-9:
        raise ValueError("parallel lines do not intersect")
    x = (b2 * first.rho - b1 * second.rho) / determinant
    y = (a1 * second.rho - a2 * first.rho) / determinant
    return x, y


def find_edges(image: np.ndarray, config: RectangleConfig) -> np.ndarray:
    grey = cv2.cvtColor(check_image(image), cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (0, 0), config.blur_sigma)
    return cv2.Canny(grey, config.canny_low, config.canny_high)


def detect_rectangles(image: np.ndarray, config: RectangleConfig | None = None) -> list[Rectangle]:
    """Find rectangles at any rotation. Largest first."""
    config = config or RectangleConfig()
    edges = find_edges(image, config)
    space = hough_transform(edges, config.theta_step)
    min_votes = int(config.min_votes_fraction * min(edges.shape))
    lines = strongest_lines(space, config.max_lines, max(min_votes, 15))
    lines = _refine(lines, edges)

    parallel = [
        pair
        for pair in itertools.combinations(lines, 2)
        if angle_between(pair[0].theta, pair[1].theta) <= config.angle_tolerance
    ]
    thick = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
    candidates = []
    for (a, b), (c, d) in itertools.combinations(parallel, 2):
        if abs(angle_between(a.theta, c.theta) - 90.0) > config.angle_tolerance:
            continue
        corners = tuple(intersection(p, q) for p, q in ((a, c), (c, b), (b, d), (d, a)))
        sides = [math.dist(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        if min(sides) < config.min_side or not _inside(corners, edges.shape):
            continue
        support = [_edge_share(thick, corners[i], corners[(i + 1) % 4]) for i in range(4)]
        if min(support) >= config.min_edge_support:
            candidates.append(Rectangle(corners, round(float(np.mean(support)), 3)))
    return _drop_duplicates(candidates)


def _refine(lines: list[Line], edges: np.ndarray) -> list[Line]:
    """Refit each line to the edge pixels close to it (total least squares)."""
    ys, xs = np.nonzero(edges)
    points = np.column_stack([xs, ys]).astype(np.float64)
    refined = []
    for line in lines:
        normal = np.array([math.cos(line.theta), math.sin(line.theta)])
        near = points[np.abs(points @ normal - line.rho) <= 2.0]
        if len(near) >= 10:
            centre = near.mean(axis=0)
            _, _, axes = np.linalg.svd(near - centre, full_matrices=False)
            fitted = axes[1]  # direction of least spread = line normal
            if abs(fitted @ normal) > math.cos(math.radians(3)):
                fitted = fitted if fitted @ normal > 0 else -fitted
                theta = math.atan2(fitted[1], fitted[0])
                line = Line(float(centre @ fitted), theta, line.votes)
        refined.append(line)
    return refined


def _inside(corners: tuple[tuple[float, float], ...], shape: tuple[int, ...]) -> bool:
    height, width = shape[:2]
    return all(-2 <= x <= width + 1 and -2 <= y <= height + 1 for x, y in corners)


def _edge_share(thick: np.ndarray, start: tuple[float, float], end: tuple[float, float]) -> float:
    """Share of sample points on a side that lie on an edge."""
    count = max(int(math.dist(start, end)), 2)
    xs = np.rint(np.linspace(start[0], end[0], count)).astype(int)
    ys = np.rint(np.linspace(start[1], end[1], count)).astype(int)
    valid = (xs >= 0) & (ys >= 0) & (xs < thick.shape[1]) & (ys < thick.shape[0])
    return float(np.sum(thick[ys[valid], xs[valid]]) / count)


def _drop_duplicates(candidates: list[Rectangle]) -> list[Rectangle]:
    """Several nearly equal rectangles share an outline: keep the best backed."""
    kept: list[Rectangle] = []
    for item in sorted(candidates, key=lambda r: (-r.support, -r.area)):
        if all(_corner_distance(item, other) > 12.0 for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda r: -r.area)


def _corner_distance(first: Rectangle, second: Rectangle) -> float:
    a, b = np.array(first.corners), np.array(second.corners)
    gaps = np.linalg.norm(a[:, None] - b[None], axis=2)
    return float(gaps.min(axis=1).max())
