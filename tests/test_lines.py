from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from cvtoolkit import (
    ConfigError,
    RectangleConfig,
    detect_rectangles,
    hough_transform,
    strongest_lines,
)
from cvtoolkit.components import label_components
from cvtoolkit.hough import Line
from cvtoolkit.original import find_perpendicular_intersections, high_accumulator
from cvtoolkit.rectangles import angle_between, intersection


@pytest.mark.parametrize("method", ["dfs", "opencv"])
def test_components(method):
    image = np.zeros((6, 8), np.uint8)
    image[1:3, 1:3] = 255
    image[3, 3] = 255  # touches only diagonally: a separate component
    image[5, 5:8] = 255
    found = label_components(image, 1, method)
    assert sorted(c.area for c in found) == [1, 3, 4]
    assert [c.area for c in label_components(image, 2, method) if c.area == 1] == []


def test_component_methods_agree_on_random_images():
    generator = np.random.default_rng(3)
    for _ in range(20):
        image = (generator.random((25, 30)) < 0.55).astype(np.uint8)
        parts = [
            sorted((c.x, c.y, c.area) for c in label_components(image, 1, method))
            for method in ("dfs", "opencv")
        ]
        assert parts[0] == parts[1]


def test_unknown_component_method():
    with pytest.raises(ValueError):
        label_components(np.zeros((3, 3), np.uint8), 1, "other")


def test_votes_match_the_definition():
    edges = np.zeros((12, 17), np.uint8)
    for x, y in ((0, 0), (16, 11), (5, 7)):
        edges[y, x] = 1
    space = hough_transform(edges, 15)
    expected = np.zeros_like(space.votes)
    for x, y in ((0, 0), (16, 11), (5, 7)):
        for column, theta in enumerate(space.thetas):
            rho = round(float(np.rint(x * math.cos(theta) + y * math.sin(theta))))
            expected[np.flatnonzero(space.rhos == rho)[0], column] += 1
    assert np.array_equal(space.votes, expected)


@pytest.mark.parametrize(("theta", "rho"), [(0, 40), (90, 25), (45, 60), (120, 10), (150, -30)])
def test_known_line_is_found(theta, rho):
    edges = np.zeros((100, 140), np.uint8)
    angle = math.radians(theta)
    ys, xs = np.mgrid[0:100, 0:140]
    edges[np.abs(xs * math.cos(angle) + ys * math.sin(angle) - rho) < 0.5] = 1
    best = strongest_lines(hough_transform(edges), 1, 10)[0]
    assert math.degrees(best.theta) == pytest.approx(theta, abs=1)
    assert best.rho == pytest.approx(rho, abs=1)


def test_opencv_finds_the_same_strongest_line():
    edges = np.zeros((200, 300), np.uint8)
    cv2.line(edges, (20, 30), (280, 160), 255, 1)
    ours = strongest_lines(hough_transform(edges), 1, 10)[0]
    rho, theta = cv2.HoughLines(edges, 1, np.pi / 180, 100)[0][0]
    assert (ours.rho, ours.theta) == pytest.approx((rho, theta), abs=1.1)


def test_near_vertical_line_is_reported_once():
    edges = np.zeros((300, 300), np.uint8)
    cv2.line(edges, (150, 0), (153, 299), 255, 1)  # theta crosses 180 -> 0
    assert len(strongest_lines(hough_transform(edges), 10, 100)) == 1


@pytest.mark.parametrize("edges", [np.zeros((3, 3, 3)), np.zeros((0, 4))])
def test_hough_input_is_checked(edges):
    with pytest.raises(ValueError):
        hough_transform(edges)
    with pytest.raises(ValueError):
        hough_transform(np.zeros((4, 4)), 0)


def test_empty_edges_give_no_lines():
    assert strongest_lines(hough_transform(np.zeros((40, 40), np.uint8)), 5, 1) == []


def test_original_helpers_work_with_the_new_transform():
    edges = np.zeros((120, 160), np.uint8)
    edges[30, 10:150] = 1
    edges[10:110, 80] = 1
    space = hough_transform(edges)
    peaks = high_accumulator(space.votes, num_peaks=10, threshold=90)
    points = find_perpendicular_intersections(peaks, space.thetas, space.rhos)
    assert any(abs(x - 80) <= 1 and abs(y - 30) <= 1 for x, y in points)


def test_intersection_and_angles():
    vertical, horizontal = Line(40, 0.0, 1), Line(25, math.pi / 2, 1)
    assert intersection(vertical, horizontal) == pytest.approx((40, 25))
    with pytest.raises(ValueError):
        intersection(vertical, Line(80, 0.0, 1))
    assert angle_between(math.radians(1), math.radians(179)) == pytest.approx(2)


def rotated(centre, half, degrees):
    angle = math.radians(degrees)
    axis = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    return np.array(centre) + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half) @ axis


@pytest.mark.parametrize("degrees", [0, 1, 17, 45, 89, 133])
def test_rotated_rectangle(scene, degrees):
    image = scene()
    corners = rotated((320, 240), (130, 70), degrees)
    cv2.fillPoly(image, [np.rint(corners).astype(np.int32)], (45, 45, 110), cv2.LINE_AA)
    found = detect_rectangles(image)
    assert len(found) == 1
    for corner in corners:
        assert min(math.dist(corner, c) for c in found[0].corners) < 3
    assert found[0].area == pytest.approx(260 * 140, rel=0.04)


def test_circle_and_triangle_are_not_rectangles(scene):
    image = scene((180, 240, 80, "red"))
    cv2.fillPoly(image, [np.array([[400, 350], [560, 350], [480, 150]])], (60, 60, 40))
    assert detect_rectangles(image) == []


@pytest.mark.parametrize("values", [{"max_lines": 2}, {"canny_low": 200}, {"theta_step": 0}])
def test_bad_rectangle_settings(values):
    with pytest.raises(ConfigError):
        RectangleConfig(**values)
