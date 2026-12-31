from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from cvtoolkit import DetectorConfig, ImageReadError, detect_circles
from cvtoolkit.circles import _longest_run, fit_circle
from cvtoolkit.synthetic import BASE_COLOURS, _draw_shape


def by_x(circles):
    return sorted(circles, key=lambda c: c.x)


def test_position_size_and_colour(scene):
    found = by_x(detect_circles(scene((150.4, 200.7, 50.5, "red"), (450, 260, 60, "green"))))
    assert [c.colour for c in found] == ["red", "green"]
    assert (found[0].x, found[0].y) == pytest.approx((150.4, 200.7), abs=0.3)
    assert found[0].radius == pytest.approx(50.5, abs=0.5)


@pytest.mark.parametrize("radius", [10, 15, 25, 35, 110, 160, 200])
def test_sizes_the_original_could_not_find(scene, radius):
    found = detect_circles(scene((320, 240, radius, "blue")))
    assert len(found) == 1
    assert found[0].colour == "blue"
    assert found[0].radius == pytest.approx(radius, abs=0.6)


@pytest.mark.parametrize("gain", [0.35, 0.6, 1.0, 1.4, 1.7])
@pytest.mark.parametrize("colour", list(BASE_COLOURS))
def test_colour_does_not_depend_on_brightness(scene, gain, colour):
    image = scene((320, 240, 70, colour)).astype(np.float32) * gain
    found = detect_circles(np.clip(image, 0, 255).astype(np.uint8))
    assert [c.colour for c in found] == [colour]


def test_full_hd_right_edge_is_searched(scene):
    # The original ignored everything beyond x = 1863.
    found = detect_circles(scene((1885, 500, 30, "red"), size=(1080, 1920)))
    assert len(found) == 1


@pytest.mark.parametrize(
    "shape",
    ["square", "triangle", "pentagon", "hexagon", "star", "pill", "ellipse", "ring", "half_disc"],
)
@pytest.mark.parametrize("turn", [0.0, 0.5, 1.1])
def test_other_shapes_are_rejected(scene, shape, turn):
    image = scene()
    _draw_shape(image, shape, 320, 240, 90, BASE_COLOURS["green"], turn)
    assert detect_circles(image) == []


def test_plain_and_noisy_backgrounds_have_no_circles(scene):
    assert detect_circles(scene(noise=0)) == []
    assert detect_circles(scene(noise=25)) == []


def test_overlapping_circles_are_separated(scene):
    found = by_x(detect_circles(scene((250, 240, 70, "red"), (355, 240, 65, "blue"))))
    assert [c.colour for c in found] == ["red", "blue"]
    assert found[0].x == pytest.approx(250, abs=2)


def test_circle_cut_by_the_frame(scene):
    found = detect_circles(scene((25, 240, 60, "red")))
    assert len(found) == 1
    assert found[0].x == pytest.approx(25, abs=3)


def test_circle_behind_a_bar(scene):
    image = scene((320, 240, 80, "green"))
    cv2.rectangle(image, (310, 0), (335, 479), (120, 150, 165), -1)
    found = detect_circles(image)
    assert len(found) == 1
    assert found[0].colour == "green"
    assert found[0].radius == pytest.approx(80, abs=2)


def test_result_is_repeatable(scene):
    image = scene((250, 240, 70, "red"), (355, 240, 65, "blue"))
    assert detect_circles(image) == detect_circles(image)


def test_both_component_methods_agree(scene):
    image = scene((150, 200, 40, "red"), (400, 260, 50, "black"))
    assert detect_circles(image) == detect_circles(image, DetectorConfig(component_method="dfs"))


def test_radius_limits_are_respected(scene):
    image = scene((150, 200, 20, "red"), (420, 240, 80, "red"))
    assert len(detect_circles(image, DetectorConfig(min_radius=40))) == 1
    assert len(detect_circles(image, DetectorConfig(max_radius_fraction=0.1))) == 1


def test_grey_and_alpha_images_are_accepted(scene):
    image = scene((320, 240, 60, "black"))
    assert len(detect_circles(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))) == 1
    assert len(detect_circles(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA))) == 1


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 5, 3), np.uint8),
        np.zeros((50, 50, 3), np.float32),
        np.zeros((9, 9, 2), np.uint8),
        None,
    ],
)
def test_unusable_arrays_raise(bad):
    with pytest.raises(ImageReadError):
        detect_circles(bad)


@pytest.mark.parametrize("size", [(1, 1), (3, 200), (20, 20)])
def test_very_small_images_do_not_crash(size):
    assert detect_circles(np.full((*size, 3), 128, np.uint8)) == []


def test_least_squares_circle_is_exact():
    angles = np.linspace(0.2, 2.4, 40)  # an arc is enough
    points = np.column_stack([5000 + 30 * np.cos(angles), 7000 + 30 * np.sin(angles)])
    assert fit_circle(points) == pytest.approx((5000, 7000, 30), abs=1e-6)


def test_longest_run_wraps_around():
    assert _longest_run(np.array([1, 1, 0, 0, 1], bool)) == 3
    assert _longest_run(np.array([1, 1, 1], bool)) == 3
    assert _longest_run(np.array([0, 0, 1, 0], bool)) == 1
    assert math.isclose(_longest_run(np.zeros(4, bool)), 0)


def test_tilted_disc_keeps_its_long_axis_as_radius(scene):
    image = scene()
    cv2.ellipse(image, (320, 240), (90, 72), 30, 0, 360, BASE_COLOURS["blue"], -1, cv2.LINE_AA)
    found = detect_circles(image)
    assert len(found) == 1
    assert found[0].radius == pytest.approx(90, abs=3)
    assert detect_circles(image, DetectorConfig(min_axis_ratio=0.9)) == []


def test_soft_stains_are_not_circles(scene):
    stain = np.zeros((480, 640), np.float32)
    cv2.circle(stain, (320, 240), 30, 1.0, -1)
    stain = cv2.GaussianBlur(stain, (0, 0), 18)[..., None]
    image = np.clip(scene() - 45 * stain, 0, 255).astype(np.uint8)
    assert detect_circles(image) == []
