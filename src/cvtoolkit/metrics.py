"""Scores for detections, colours and tracks, computed against ground truth."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .synthetic import TrueCircle

MATCH_IOU = 0.5


class HasCircle(Protocol):
    x: float
    y: float
    radius: float


def circle_iou(first: HasCircle, second: HasCircle) -> float:
    """Intersection over union of two discs (exact, from the lens area)."""
    r, s = first.radius, second.radius
    if r <= 0 or s <= 0:
        return 0.0
    d = math.hypot(first.x - second.x, first.y - second.y)
    if d >= r + s:
        return 0.0
    if d <= abs(r - s):
        shared = math.pi * min(r, s) ** 2
    else:
        a = math.acos(max(-1.0, min(1.0, (d * d + r * r - s * s) / (2 * d * r))))
        b = math.acos(max(-1.0, min(1.0, (d * d + s * s - r * r) / (2 * d * s))))
        shared = r * r * (a - math.sin(2 * a) / 2) + s * s * (b - math.sin(2 * b) / 2)
    return shared / (math.pi * (r * r + s * s) - shared)


def match(truth: Sequence[HasCircle], found: Sequence[HasCircle]) -> dict[int, int]:
    """Pair truth and detections by highest overlap first. ``{truth: found}``."""
    pairs = [(circle_iou(t, f), i, j) for i, t in enumerate(truth) for j, f in enumerate(found)]
    pairs = sorted((p for p in pairs if p[0] >= MATCH_IOU), key=lambda p: (-p[0], p[1], p[2]))
    result: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in pairs:
        if i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


@dataclass
class DetectionScore:
    """Running totals; add images one by one, then read the properties."""

    true_positives: int = 0
    false_positives: int = 0
    misses: int = 0
    colour_correct: int = 0
    colour_total: int = 0
    colour_correct_no_black: int = 0
    colour_total_no_black: int = 0
    centre_errors: list[float] = field(default_factory=list)
    radius_errors: list[float] = field(default_factory=list)
    confusion: Counter = field(default_factory=Counter)  # (actual, named) -> count

    def add(self, truth: Sequence[TrueCircle], found: Sequence, colours: Sequence[str]) -> None:
        """Mostly hidden circles count neither as a hit nor as a miss."""
        pairs = match(truth, found)
        self.false_positives += len(found) - len(pairs)
        for index, circle in enumerate(truth):
            if not circle.scored:
                continue
            if index not in pairs:
                self.misses += 1
                continue
            other = found[pairs[index]]
            named = colours[pairs[index]]
            self.true_positives += 1
            self.centre_errors.append(math.hypot(circle.x - other.x, circle.y - other.y))
            self.radius_errors.append(abs(circle.radius - other.radius))
            self.confusion[circle.colour, named] += 1
            correct = named == circle.colour
            self.colour_total += 1
            self.colour_correct += correct
            if circle.colour != "black":
                self.colour_total_no_black += 1
                self.colour_correct_no_black += correct

    def merge(self, other: DetectionScore) -> None:
        for name in (
            "true_positives",
            "false_positives",
            "misses",
            "colour_correct",
            "colour_total",
            "colour_correct_no_black",
            "colour_total_no_black",
            "centre_errors",
            "radius_errors",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.confusion.update(other.confusion)

    def confusion_table(self) -> dict[str, dict[str, int]]:
        table: dict[str, dict[str, int]] = {}
        for (actual, named), count in sorted(self.confusion.items()):
            table.setdefault(actual, {})[named] = count
        return table

    @property
    def precision(self) -> float | None:
        return _ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float | None:
        return _ratio(self.true_positives, self.true_positives + self.misses)

    @property
    def f1(self) -> float | None:
        total = 2 * self.true_positives + self.false_positives + self.misses
        return _ratio(2 * self.true_positives, total)

    def summary(self) -> dict:
        return {
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "misses": self.misses,
            "precision": _round(self.precision),
            "recall": _round(self.recall),
            "f1": _round(self.f1),
            "colour_accuracy": _round(_ratio(self.colour_correct, self.colour_total)),
            "colour_accuracy_without_black": _round(
                _ratio(self.colour_correct_no_black, self.colour_total_no_black)
            ),
            "mean_centre_error_px": _round(_mean(self.centre_errors)),
            "mean_radius_error_px": _round(_mean(self.radius_errors)),
        }


@dataclass
class TrackScore:
    """CLEAR-MOT style counts plus IDF1 for one or more sequences."""

    truth_total: int = 0
    false_positives: int = 0
    misses: int = 0
    switches: int = 0
    identity_hits: int = 0
    found_total: int = 0
    circles: int = 0
    tracks: int = 0

    def add(
        self,
        truth: Sequence[Sequence[TrueCircle]],
        found: Sequence[Sequence],
        ids: Sequence[Sequence[int]],
    ) -> None:
        """Score one sequence. ``ids`` holds the assigned number per detection."""
        last: dict[int, int] = {}
        together: dict[tuple[int, int], int] = defaultdict(int)
        for circles, detections, numbers in zip(truth, found, ids, strict=True):
            pairs = match(circles, detections)
            ignored = {pairs[i] for i, c in enumerate(circles) if not c.scored and i in pairs}
            self.false_positives += len(detections) - len(pairs)
            self.found_total += len(detections) - len(ignored)
            for index, circle in enumerate(circles):
                if not circle.scored:
                    continue
                self.truth_total += 1
                if index not in pairs:
                    self.misses += 1
                    continue
                number = numbers[pairs[index]]
                together[circle.circle_id, number] += 1
                if last.get(circle.circle_id, number) != number:
                    self.switches += 1
                last[circle.circle_id] = number
        self.circles += len({c.circle_id for frame in truth for c in frame if c.scored})
        self.tracks += len({number for frame in ids for number in frame})
        self.identity_hits += _best_identity_match(together)

    @property
    def mota(self) -> float | None:
        errors = self.false_positives + self.misses + self.switches
        return 1 - errors / self.truth_total if self.truth_total else None

    @property
    def idf1(self) -> float | None:
        return _ratio(2 * self.identity_hits, self.truth_total + self.found_total)

    def summary(self) -> dict:
        return {
            "true_circles": self.circles,
            "assigned_numbers": self.tracks,
            "identity_switches": self.switches,
            "misses": self.misses,
            "false_positives": self.false_positives,
            "mota": _round(self.mota),
            "idf1": _round(self.idf1),
        }


def _best_identity_match(together: dict[tuple[int, int], int]) -> int:
    """Best one-to-one pairing of true circles and numbers.

    Dynamic programming over subsets of true circles: exact, and fast because
    a scene has only a handful of circles.
    """
    names = sorted({circle for circle, _ in together})
    best = {0: 0}
    for number in sorted({number for _, number in together}):
        updated = dict(best)
        for used, score in best.items():
            for bit, circle in enumerate(names):
                gain = together.get((circle, number), 0)
                if gain and not used >> bit & 1:
                    key = used | 1 << bit
                    updated[key] = max(updated.get(key, 0), score + gain)
        best = updated
    return max(best.values())


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)
