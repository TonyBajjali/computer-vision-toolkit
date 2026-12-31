from __future__ import annotations

import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cvtoolkit.metrics import DetectionScore, TrackScore, _best_identity_match, circle_iou, match
from cvtoolkit.synthetic import (
    CATEGORIES,
    SCENARIOS,
    STRESS,
    TrueCircle,
    _disc,
    export_dataset,
    make_image,
    make_rectangles,
    make_sequence,
)


def disc(x, y, r, colour="red"):
    return SimpleNamespace(x=x, y=y, radius=r, colour=colour)


def test_scenes_are_reproducible_and_splits_differ():
    first, again, other = (make_image(s, "mixed", 1) for s in ("dev", "dev", "eval"))
    assert np.array_equal(first.image, again.image)
    assert first.circles == again.circles
    assert not np.array_equal(first.image, other.image)


@pytest.mark.parametrize("category", [*CATEGORIES, *STRESS])
def test_every_category(category):
    scene = make_image("dev", category, 3)
    assert scene.image.shape == (720, 1280, 3)
    assert scene.image.dtype == np.uint8
    assert bool(scene.circles) == (category != "no_circles")
    assert all(0 < c.visible <= 1 for c in scene.circles)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_every_scenario(scenario):
    scenes = make_sequence("dev", scenario, 0, frames=4)
    assert len(scenes) == 4
    numbers = [[c.circle_id for c in scene.circles] for scene in scenes]
    assert all(n == numbers[0] for n in numbers)


def test_drawn_disc_has_the_exact_area():
    image = np.zeros((200, 200), np.uint8)
    _disc(image, 100.3, 99.6, 40.0, 255)
    assert math.sqrt(image.sum() / 255 / math.pi) == pytest.approx(40, abs=0.05)
    _disc(image, -500, -500, 10, 255)  # outside: must not fail


def test_visible_share_of_a_covered_circle():
    overlapping = [make_image("dev", "overlap", i) for i in range(4)]
    assert min(c.visible for s in overlapping for c in s.circles) < 0.95


def test_rectangles_scene():
    scene = make_rectangles("dev", 0)
    assert 1 <= len(scene.rectangles) <= 3
    assert all(len(corners) == 4 for corners in scene.rectangles)


def test_export(tmp_path):
    count = export_dataset(tmp_path, "dev", per_category=1, sequences=0)
    data = json.loads((tmp_path / "dev" / "annotations.json").read_text(encoding="utf-8"))
    assert count == len(CATEGORIES) == len(data["images"])
    assert all((tmp_path / "dev" / item["file"]).exists() for item in data["images"])


def test_iou_against_counting_pixels():
    a, b = disc(100, 100, 60), disc(150, 110, 45)
    ys, xs = np.mgrid[0:220, 0:260]
    first = (xs - a.x) ** 2 + (ys - a.y) ** 2 <= a.radius**2
    second = (xs - b.x) ** 2 + (ys - b.y) ** 2 <= b.radius**2
    assert circle_iou(a, b) == pytest.approx(
        (first & second).sum() / (first | second).sum(), abs=0.005
    )
    assert circle_iou(a, a) == pytest.approx(1)
    assert circle_iou(a, disc(500, 500, 10)) == 0
    assert circle_iou(disc(0, 0, 10), disc(0, 0, 5)) == pytest.approx(0.25)
    assert circle_iou(a, disc(100, 100, 0)) == 0


def test_match_uses_each_circle_once():
    assert match([disc(0, 0, 10), disc(3, 0, 10)], [disc(2.9, 0, 10)]) == {1: 0}


def test_detection_score():
    truth = [
        TrueCircle(0, 0, 10, "red"),
        TrueCircle(50, 0, 10, "blue"),
        TrueCircle(99, 0, 10, "red", 0.2),
    ]
    found = [disc(3, 4, 11), disc(200, 0, 10), disc(99, 0, 10)]
    score = DetectionScore()
    score.add(truth, found, ["red", "red", "red"])
    # One hit, one miss, one false alarm; the mostly hidden circle is ignored.
    assert (score.true_positives, score.misses, score.false_positives) == (1, 1, 1)
    assert (score.precision, score.recall, score.f1) == (0.5, 0.5, 0.5)
    assert score.centre_errors == [5.0]
    assert score.radius_errors == [1.0]


def test_empty_scores_are_undefined_not_perfect():
    score = DetectionScore()
    score.add([], [], [])
    assert score.precision is None
    assert score.summary()["colour_accuracy"] is None


def test_track_score_counts_switches():
    truth = [[TrueCircle(0, 0, 10, "red", 1.0, 1)] for _ in range(4)]
    found = [[disc(0, 0, 10)] for _ in range(4)]
    score = TrackScore()
    score.add(truth, found, [[7], [7], [8], [8]])
    assert score.switches == 1
    assert score.mota == 0.75
    assert score.idf1 == 0.5


def test_identity_match_against_brute_force():
    generator = np.random.default_rng(2)
    for _ in range(30):
        table = generator.integers(0, 6, (3, 4))
        together = {(i, j): int(table[i, j]) for i in range(3) for j in range(4) if table[i, j]}
        best = max(
            sum(table[i, p[i]] for i in range(3)) for p in itertools.permutations(range(4), 3)
        )
        assert _best_identity_match(together) == best


def test_scores_can_be_merged():
    parts = []
    for name in ("red", "blue"):
        score = DetectionScore()
        score.add([TrueCircle(0, 0, 10, "red")], [disc(0, 0, 10)], [name])
        parts.append(score)
    parts[0].merge(parts[1])
    assert parts[0].true_positives == 2
    assert parts[0].confusion_table() == {"red": {"blue": 1, "red": 1}}
    assert parts[0].summary()["colour_accuracy"] == 0.5
