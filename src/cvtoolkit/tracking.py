"""Following circles from frame to frame.

Like the original, a circle keeps its number when it appears close to where it
was. The original compared against every number ever used, in creation order,
with a fixed 15-pixel limit. This version predicts the next position, scales
the search distance with the circle, matches the closest pairs first and keeps
a number alive while a circle is hidden for a few frames.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .circles import Circle, detect_circles
from .config import DetectorConfig, TrackerConfig


@dataclass(frozen=True)
class TrackedCircle:
    frame: int  # starts at 1, like the original table
    circle_id: int
    circle: Circle
    colour: str  # most common colour over the track so far

    def to_row(self) -> dict:
        """One table row in the format of the original script."""
        return {
            "image": self.frame,
            "circle_id": self.circle_id,
            "x": round(self.circle.x),
            "y": round(self.circle.y),
            "radius": round(self.circle.radius),
            "color": self.colour,
        }


@dataclass
class _Track:
    circle_id: int
    x: float
    y: float
    radius: float
    colours: Counter = field(default_factory=Counter)
    vx: float = 0.0
    vy: float = 0.0
    seen: int = 1
    missed: int = 0

    @property
    def colour(self) -> str:
        return self.colours.most_common(1)[0][0]

    def predicted(self) -> tuple[float, float]:
        steps = self.missed + 1
        return self.x + self.vx * steps, self.y + self.vy * steps


class CircleTracker:
    """Feed detections frame by frame with :meth:`update`."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._frame = 0

    def update(self, circles: Iterable[Circle]) -> list[TrackedCircle]:
        """Assign a number to every circle of the next frame."""
        circles = list(circles)
        self._frame += 1
        assigned = self._match(circles)

        matched: set[int] = set()
        result = []
        for index, circle in enumerate(circles):
            track = assigned.get(index)
            if track is None:
                track = _Track(self._next_id, circle.x, circle.y, circle.radius)
                self._next_id += 1
                self._tracks.append(track)
            else:
                self._move(track, circle)
            track.colours[circle.colour] += 1
            matched.add(track.circle_id)
            result.append(TrackedCircle(self._frame, track.circle_id, circle, track.colour))

        for track in self._tracks:
            if track.circle_id not in matched:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.config.max_missed]
        return result

    def _match(self, circles: list[Circle]) -> dict[int, _Track]:
        """Cheapest pairs first; every circle and every track is used once."""
        pairs = []
        for track in self._tracks:
            for index, circle in enumerate(circles):
                cost = self._cost(track, circle)
                if cost is not None:
                    pairs.append((cost, track.circle_id, index, track))
        pairs.sort(key=lambda pair: pair[:3])
        used_tracks: set[int] = set()
        assigned: dict[int, _Track] = {}
        for _, circle_id, index, track in pairs:
            if circle_id not in used_tracks and index not in assigned:
                used_tracks.add(circle_id)
                assigned[index] = track
        return assigned

    def _cost(self, track: _Track, circle: Circle) -> float | None:
        """Distance in units of the search radius plus penalties, or None."""
        gate = max(self.config.min_gate, self.config.gate_radius * track.radius)
        px, py = track.predicted()
        distance = math.hypot(circle.x - px, circle.y - py)
        if distance > gate:
            return None
        size_change = abs(circle.radius - track.radius) / max(circle.radius, track.radius)
        cost = distance / gate + self.config.size_penalty * size_change
        if circle.colour != track.colour:
            cost += self.config.colour_penalty
        return cost

    def _move(self, track: _Track, circle: Circle) -> None:
        steps = track.missed + 1
        vx, vy = (circle.x - track.x) / steps, (circle.y - track.y) / steps
        weight = 1.0 if track.seen == 1 else self.config.velocity_smoothing
        track.vx = weight * vx + (1 - weight) * track.vx
        track.vy = weight * vy + (1 - weight) * track.vy
        track.x, track.y, track.radius = circle.x, circle.y, circle.radius
        track.seen += 1
        track.missed = 0


def track_images(
    frames: Iterable[np.ndarray | str | Path],
    detector: DetectorConfig | None = None,
    tracker: TrackerConfig | None = None,
) -> list[list[TrackedCircle]]:
    """Detect and track circles over consecutive frames."""
    follow = CircleTracker(tracker)
    return [follow.update(detect_circles(frame, detector)) for frame in frames]
