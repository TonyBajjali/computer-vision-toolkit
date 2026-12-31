"""Drawing results on top of images."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .circles import Circle
from .rectangles import Rectangle
from .tracking import TrackedCircle

# BGR line colours that stay visible on muted scenes.
_MARK = {
    "red": (60, 60, 255),
    "green": (60, 220, 60),
    "blue": (255, 150, 40),
    "black": (255, 255, 255),
    "unknown": (0, 215, 255),
}


def _label(image: np.ndarray, text: str, circle: Circle) -> None:
    """Write inside the circle, or beside it when the circle is too small."""
    scale = max(0.5, min(image.shape[:2]) / 900)
    weight = max(1, round(2 * scale))
    (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)
    x, y = circle.x, circle.y + height / 2
    if width + 6 > 1.8 * circle.radius:
        y = circle.y - circle.radius - 12
        if y < height + 4:
            y = circle.y + circle.radius + height + 12
    left = int(min(max(x - width / 2, 2), image.shape[1] - width - 2))
    base = int(min(max(y, height + 4), image.shape[0] - 6))
    cv2.rectangle(
        image, (left - 3, base - height - 4), (left + width + 3, base + 5), (30, 30, 30), -1
    )
    cv2.putText(
        image,
        text,
        (left, base),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        weight,
        cv2.LINE_AA,
    )


def draw_circles(image: np.ndarray, circles: Iterable[Circle]) -> np.ndarray:
    """Outline every circle and write its colour name."""
    result = image.copy()
    for circle in circles:
        mark = _MARK.get(circle.colour, _MARK["unknown"])
        centre = (round(circle.x), round(circle.y))
        cv2.circle(result, centre, round(circle.radius), mark, 3, cv2.LINE_AA)
        _label(result, circle.colour, circle)
    return result


def draw_tracks(image: np.ndarray, tracked: Iterable[TrackedCircle]) -> np.ndarray:
    """Outline every circle and write its number and colour."""
    result = image.copy()
    for item in tracked:
        circle = item.circle
        mark = _MARK.get(item.colour, _MARK["unknown"])
        centre = (round(circle.x), round(circle.y))
        cv2.circle(result, centre, round(circle.radius), mark, 3, cv2.LINE_AA)
        _label(result, f"#{item.circle_id} {item.colour}", circle)
    return result


def draw_rectangles(image: np.ndarray, rectangles: Iterable[Rectangle]) -> np.ndarray:
    """Outline every rectangle and mark its corners."""
    result = image.copy()
    for rectangle in rectangles:
        points = np.rint(rectangle.corners).astype(np.int32)
        cv2.polylines(result, [points], True, (0, 215, 255), 3, cv2.LINE_AA)
        for x, y in points.tolist():
            cv2.circle(result, (x, y), 7, (60, 60, 255), -1, cv2.LINE_AA)
    return result
