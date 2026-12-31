"""Coloured-circle detection.

The steps follow the original 2025 design: make a binary mask, clean it, split
it into connected components, keep the round ones and name their colour. The
steps themselves were improved; see docs/algorithms.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .background import Foreground, find_foreground
from .colour import classify_pixels
from .components import Component, label_components
from .config import DetectorConfig
from .imageio import check_image, read_image

_ARC_BINS = 72  # 5 degrees each
_SHARP_SHARE = 0.35  # part of the outline that must have a sharp edge
_ROUND = 0.95  # axis ratio above which a shape is treated as an exact circle


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float
    colour: str
    confidence: float  # share of pixels that voted for the colour

    def to_dict(self) -> dict:
        return asdict(self)


class _Disc(NamedTuple):
    x: float
    y: float
    radius: float
    tilted: bool = False  # an ellipse; the radius is its long half-axis


def detect_circles(
    image: np.ndarray | str | Path, config: DetectorConfig | None = None
) -> list[Circle]:
    """Find coloured circles in an image (array or file path)."""
    config = config or DetectorConfig()
    if isinstance(image, (str, Path)):
        image = read_image(image)
    image = check_image(image)
    short_side = min(image.shape[:2])
    max_radius = config.max_radius_fraction * short_side

    foreground = find_foreground(
        image,
        config.min_contrast,
        config.noise_factor,
        config.blur_fraction * short_side,
    )
    mask = _clean(foreground.mask, config.min_radius)
    min_area = int(0.35 * math.pi * config.min_radius**2)

    shapes: list[_Disc] = []
    for component in label_components(mask, min_area, config.component_method):
        for circle in _circles_in_component(component, image.shape[:2], config):
            if config.min_radius <= circle.radius <= max_radius:
                shapes.append(circle)
    shapes = _drop_duplicates(shapes)
    shapes = [
        refined
        for shape in shapes
        if (refined := _refine_radius(foreground.distance, shape, config.max_edge_width))
    ]
    return [_name_colour(foreground, shape, shapes, config) for shape in shapes]


def _clean(mask: np.ndarray, min_radius: float) -> np.ndarray:
    """Opening removes specks, closing fills gaps; both scale with min_radius."""
    size = max(3, 2 * int(0.3 * min_radius) + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def fit_circle(points: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle through points (Kasa's method).

    x^2 + y^2 = 2 a x + 2 b y + c is linear in (a, b, c); the centre is (a, b)
    and the radius is sqrt(c + a^2 + b^2). Points are centred first so that the
    equations stay well conditioned.
    """
    origin = points.mean(axis=0)
    x, y = (points - origin).T
    matrix = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    a, b, c = np.linalg.lstsq(matrix, x * x + y * y, rcond=None)[0]
    radius = math.sqrt(max(c + a * a + b * b, 0.0))
    return float(a + origin[0]), float(b + origin[1]), radius


def _circles_in_component(
    component: Component, image_size: tuple[int, int], config: DetectorConfig
) -> list[_Disc]:
    """Return circles in image coordinates; empty if the shape is not round."""
    padded = cv2.copyMakeBorder(component.mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len)[:, 0, :]
    offset = np.array([component.x - 1, component.y - 1], dtype=np.float64)

    # Contour points on the image border belong to the frame, not to the shape.
    height, width = image_size
    in_image = contour + offset
    inside = (
        (in_image[:, 0] > 1)
        & (in_image[:, 1] > 1)
        & (in_image[:, 0] < width - 2)
        & (in_image[:, 1] < height - 2)
    )
    outline = contour[inside].astype(np.float64)
    if len(outline) < 8:
        return []

    whole = _whole_circle(outline, padded, config) if inside.all() else None
    found = [whole] if whole else _overlapping_circles(outline, contour, padded, config)
    # findContours returns pixel centres of the outermost pixels, so the true
    # edge lies half a pixel further out.
    return [_Disc(d.x + offset[0], d.y + offset[1], d.radius + 0.5, d.tilted) for d in found]


def _whole_circle(outline: np.ndarray, mask: np.ndarray, config: DetectorConfig) -> _Disc | None:
    """Accept a separate, complete circle (the common case).

    The original compared the area with the enclosing circle, which also
    accepts squares. Here the outline must follow a fitted ellipse closely. A
    slightly flattened ellipse is a disc seen at an angle; its long half-axis
    is the radius of the disc.
    """
    points = outline.astype(np.float32).reshape(-1, 1, 2)
    (x, y), axes, angle = cv2.fitEllipse(points)
    long, short = max(axes) / 2, min(axes) / 2
    if not np.isfinite([x, y, long, short]).all() or long <= 0:
        return None
    if short / long < config.min_axis_ratio:
        return None
    turn = math.radians(angle)
    dx, dy = outline[:, 0] - x, outline[:, 1] - y
    u = (dx * math.cos(turn) + dy * math.sin(turn)) / (axes[0] / 2)
    v = (dy * math.cos(turn) - dx * math.sin(turn)) / (axes[1] / 2)
    deviation = float(np.std(np.hypot(u, v)))
    # A pixel grid alone causes about half a pixel of deviation.
    if deviation > max(config.max_outline_deviation, 0.5 / long):
        return None
    if _interior_share(mask, x, y, short) < config.min_interior:
        return None  # a ring
    if short / long > _ROUND:
        return _Disc(*fit_circle(outline))
    return _Disc(float(x), float(y), long, tilted=True)


def _overlapping_circles(
    outline: np.ndarray, contour: np.ndarray, mask: np.ndarray, config: DetectorConfig
) -> list[_Disc]:
    """Find circles whose outline is only partly visible.

    RANSAC: circles through three random outline points are scored by how much
    of their circumference is backed by the outline. The best one is accepted,
    its points are removed, and the search repeats.
    """
    hull = cv2.contourArea(cv2.convexHull(contour.astype(np.int32)))
    solidity = np.count_nonzero(mask) / hull if hull > 0 else 0.0
    convex = solidity > 0.96
    needed = config.min_convex_coverage if convex else config.min_arc_coverage

    generator = np.random.default_rng(config.ransac_seed)
    remaining = outline
    found: list[_Disc] = []
    for _ in range(config.max_circles_per_component):
        best = _best_arc(remaining, needed, mask, config, generator)
        if best is None:
            break
        x, y, radius, _ = best
        found.append(best)
        distance = np.abs(np.hypot(remaining[:, 0] - x, remaining[:, 1] - y) - radius)
        remaining = remaining[distance > max(2.5, 0.05 * radius)]
        if len(remaining) < 12:
            break
    if convex and _outside_share(mask, found) > 0.08:
        return []  # rounded ends of a longer shape, not cut or merged circles
    return found


def _best_arc(
    points: np.ndarray,
    needed: float,
    mask: np.ndarray,
    config: DetectorConfig,
    generator: np.random.Generator,
) -> _Disc | None:
    count = len(points)
    # Three points from one stretch of outline are likely to share a circle.
    # The stretch length is log-uniform, so short arcs get their chance too.
    shortest = min(12.0, count / 2)
    span = np.exp(
        generator.uniform(math.log(shortest), math.log(0.75 * count), config.ransac_iterations)
    ).astype(int)
    start = generator.integers(0, count, config.ransac_iterations)
    first = points[start]
    second = points[(start + span // 2) % count]
    third = points[(start + span) % count]
    centres, radii = _circles_through(first, second, third)
    limit = max(mask.shape)
    usable = np.isfinite(radii) & (radii >= config.min_radius * 0.8) & (radii <= limit)

    best_score, best = 0.0, None
    for (x, y), radius in zip(centres[usable], radii[usable], strict=True):
        coverage, longest, support = _arc_support(points, x, y, radius)
        if coverage > best_score and longest >= 0.5 * config.min_longest_arc:
            best_score, best = coverage, support
    if best is None or len(best) < 8:
        return None

    x, y, radius = fit_circle(best)
    if radius < config.min_radius * 0.8 or radius > limit:
        return None
    coverage, longest, _ = _arc_support(points, x, y, radius)
    if coverage < needed or longest < config.min_longest_arc:
        return None
    if _interior_share(mask, x, y, radius) < config.min_interior:
        return None
    return _Disc(x, y, radius)


def _circles_through(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circumscribed circles of many triangles at once."""
    b, c = q - p, r - p
    cross = 2 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    b2, c2 = (b**2).sum(axis=1), (c**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux = (c[:, 1] * b2 - b[:, 1] * c2) / cross
        uy = (b[:, 0] * c2 - c[:, 0] * b2) / cross
    return p + np.column_stack([ux, uy]), np.hypot(ux, uy)


def _arc_support(
    points: np.ndarray, x: float, y: float, radius: float
) -> tuple[float, float, np.ndarray]:
    """Covered share of the circumference, longest unbroken arc, and its points."""
    dx, dy = points[:, 0] - x, points[:, 1] - y
    near = np.abs(np.hypot(dx, dy) - radius) <= max(1.3, 0.018 * radius)
    if not near.any():
        return 0.0, 0.0, points[:0]
    angles = np.arctan2(dy[near], dx[near])
    bins = ((angles + math.pi) / (2 * math.pi) * _ARC_BINS).astype(int) % _ARC_BINS
    hit = np.zeros(_ARC_BINS, dtype=bool)
    hit[bins] = True
    return float(hit.mean()), _longest_run(hit) / _ARC_BINS, points[near]


def _longest_run(hit: np.ndarray) -> int:
    """Longest run of True values on a ring."""
    if hit.all():
        return len(hit)
    gaps = np.flatnonzero(~hit)
    steps = np.diff(np.append(gaps, gaps[0] + len(hit)))
    return int(steps.max() - 1)


def _interior_share(mask: np.ndarray, x: float, y: float, radius: float) -> float:
    rows, cols = np.ogrid[: mask.shape[0], : mask.shape[1]]
    disc = (cols - x) ** 2 + (rows - y) ** 2 <= (0.9 * radius) ** 2
    return float(np.mean(mask[disc] > 0)) if disc.any() else 0.0


def _refine_radius(distance: np.ndarray, disc: _Disc, max_edge_width: float) -> _Disc | None:
    """Move the edge to where the contrast has fallen to one half.

    Returns None when the contrast fades out slowly: that is a stain or a
    texture, not the edge of an object.

    A low mask threshold sits on the outer foot of a blurred edge and makes
    circles too large. The contrast is read along 72 rays; the median crossing
    is used, so rays into a neighbour or an occluder do no harm.
    """
    x, y, radius, tilted = disc
    angles = np.linspace(0, 2 * math.pi, _ARC_BINS, endpoint=False)
    reach = np.arange(max(1.0, 0.75 * radius), 1.15 * radius + 4.0, 0.25)
    xs = (x + np.outer(np.cos(angles), reach)).astype(np.float32)
    ys = (y + np.outer(np.sin(angles), reach)).astype(np.float32)
    profile = cv2.remap(distance, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    plateau = np.median(profile[:, : max(2, len(reach) // 6)], axis=1, keepdims=True)
    faded = _crossing(profile, reach, 0.25 * plateau)
    started = np.minimum(_crossing(profile, reach, 0.75 * plateau), reach[-1])
    width = np.sort(faded - started)
    # Rays into a neighbour never fade, so only part of the edge must be sharp.
    if width[int(_SHARP_SHARE * _ARC_BINS)] > max(7.0, max_edge_width * radius):
        return None
    below = profile < 0.5 * plateau
    crossed = below.any(axis=1)
    if tilted or np.count_nonzero(crossed) < _ARC_BINS // 4:
        return disc
    edges = reach[np.argmax(below[crossed], axis=1)] - 0.125
    refined = float(np.median(edges))
    limit = max(5.0, 0.12 * radius)
    return disc._replace(radius=refined) if abs(refined - radius) <= limit else disc


def _crossing(profile: np.ndarray, reach: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Distance at which each ray first falls below its level (infinite if never)."""
    below = profile < level
    return np.where(below.any(axis=1), reach[np.argmax(below, axis=1)], np.inf)


def _outside_share(mask: np.ndarray, circles: list[_Disc]) -> float:
    """Share of the component that none of the circles covers."""
    rows, cols = np.nonzero(mask)
    outside = np.ones(len(rows), dtype=bool)
    for x, y, radius, _ in circles:
        outside &= (cols - x) ** 2 + (rows - y) ** 2 > (radius + 2) ** 2
    return float(np.mean(outside))


def _drop_duplicates(
    shapes: list[_Disc],
) -> list[_Disc]:
    """Keep one circle where two describe nearly the same disc (largest first)."""
    kept: list[_Disc] = []
    for disc in sorted(shapes, key=lambda s: (-s.radius, s.x, s.y)):
        if all(math.hypot(disc.x - k.x, disc.y - k.y) > 0.4 * k.radius for k in kept):
            kept.append(disc)
    return sorted(kept)


def _name_colour(
    foreground: Foreground,
    shape: _Disc,
    others: list[_Disc],
    config: DetectorConfig,
) -> Circle:
    x, y, radius, _ = shape
    height, width = foreground.mask.shape
    reach = config.colour.sample_radius * radius
    x0, x1 = max(0, int(x - reach)), min(width, int(x + reach) + 2)
    y0, y1 = max(0, int(y - reach)), min(height, int(y + reach) + 2)
    rows, cols = np.mgrid[y0:y1, x0:x1]
    inside = (cols - x) ** 2 + (rows - y) ** 2 <= reach**2
    inside &= foreground.mask[y0:y1, x0:x1] > 0
    alone = inside.copy()
    for other in others:
        if other != shape:
            alone &= (cols - other.x) ** 2 + (rows - other.y) ** 2 > (other.radius + 2) ** 2
    # Prefer pixels that no neighbouring circle covers, if enough are left.
    chosen = alone if np.count_nonzero(alone) >= 0.2 * max(np.count_nonzero(inside), 1) else inside
    row = min(max(round(y), 0), height - 1)
    col = min(max(round(x), 0), width - 1)
    nearby = cv2.cvtColor(foreground.background[row : row + 1, col : col + 1], cv2.COLOR_LAB2BGR)
    pixels = foreground.smooth[y0:y1, x0:x1][chosen]
    name, share = classify_pixels(pixels, nearby[0, 0], config.colour)
    return Circle(round(x, 2), round(y, 2), round(radius, 2), name, round(share, 3))
