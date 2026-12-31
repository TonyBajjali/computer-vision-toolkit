from __future__ import annotations

from cvtoolkit import Circle, CircleTracker, TrackerConfig, track_images


def circle(x, y=100.0, radius=50.0, colour="red"):
    return Circle(x, y, radius, colour, 1.0)


def ids(tracker, frames):
    return [[item.circle_id for item in tracker.update(frame)] for frame in frames]


def test_steady_circle_keeps_its_number():
    assert ids(CircleTracker(), [[circle(100)], [circle(103)], [circle(99)]]) == [[1], [1], [1]]


def test_fast_circle_keeps_its_number():
    # 40 pixels per frame: the original tracker (15 pixels) lost it every time.
    assert ids(CircleTracker(), [[circle(100 + 40 * i)] for i in range(10)]) == [[1]] * 10


def test_hidden_circle_returns_with_the_same_number():
    frames = [[circle(100 + 20 * i)] for i in range(4)] + [[]] * 5 + [[circle(280)]]
    assert ids(CircleTracker(), frames)[-1] == [1]


def test_number_expires():
    tracker = CircleTracker(TrackerConfig(max_missed=2))
    assert ids(tracker, [[circle(100)], [], [], [], [circle(100)]])[-1] == [2]


def test_one_number_is_never_used_twice_in_a_frame():
    # The original gave both circles the same number.
    result = ids(CircleTracker(), [[circle(100)], [circle(97), circle(106)]])
    assert sorted(result[1]) == [1, 2]
    assert result[1][0] == 1  # the closer one keeps it


def test_colour_decides_between_close_circles():
    first = [circle(100, colour="red"), circle(130, colour="blue")]
    second = [circle(116, colour="blue"), circle(112, colour="red")]
    result = ids(CircleTracker(), [first, second])
    assert result == [[1, 2], [2, 1]]


def test_crossing_circles():
    frames = [
        [circle(100 + 20 * i, 100, colour="red"), circle(500 - 20 * i, 110, colour="green")]
        for i in range(20)
    ]
    assert ids(CircleTracker(), frames) == [[1, 2]] * 20


def test_colour_name_is_the_majority():
    tracker = CircleTracker()
    for colour in ("red", "red", "unknown"):
        result = tracker.update([circle(100, colour=colour)])
    assert result[0].colour == "red"


def test_table_row_keeps_the_original_format():
    row = CircleTracker().update([circle(100.4, 99.6, 50.2)])[0].to_row()
    assert row == {"image": 1, "circle_id": 1, "x": 100, "y": 100, "radius": 50, "color": "red"}


def test_from_images(scene):
    frames = [scene((150 + 30 * i, 200, 40, "blue")) for i in range(4)]
    assert [[t.circle_id for t in frame] for frame in track_images(frames)] == [[1]] * 4
