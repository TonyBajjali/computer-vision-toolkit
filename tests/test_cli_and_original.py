from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cvtoolkit.cli import main
from cvtoolkit.imageio import write_image
from cvtoolkit.original import detect_colored_circles, track_circles_over_time


def run(capsys, *arguments):
    code = main([str(a) for a in arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_detect(tmp_path, capsys, scene):
    write_image(tmp_path / "in.png", scene((200, 200, 40, "red")))
    code, out, _ = run(
        capsys, "detect", tmp_path / "in.png", "--output", tmp_path / "out" / "o.png"
    )
    assert code == 0
    assert json.loads(out)[0]["colour"] == "red"
    assert (tmp_path / "out" / "o.png").exists()


def test_track(tmp_path, capsys, scene):
    for i in range(3):
        write_image(tmp_path / "frames" / f"{i}.png", scene((200 + 30 * i, 200, 40, "green")))
    code, out, _ = run(capsys, "track", tmp_path / "frames", "--output", tmp_path / "marked")
    assert code == 0
    assert [row["circle_id"] for row in json.loads(out)["table"]] == [1, 1, 1]
    assert len(list((tmp_path / "marked").iterdir())) == 3


def test_rectangles(tmp_path, capsys, scene):
    image = scene()
    cv2.rectangle(image, (200, 150), (420, 300), (45, 45, 110), -1)
    write_image(tmp_path / "in.png", image)
    code, out, _ = run(capsys, "rectangles", tmp_path / "in.png", "--output", tmp_path / "o.png")
    assert code == 0
    assert len(json.loads(out)[0]["corners"]) == 4


def test_generate_and_config(tmp_path, capsys):
    code, out, _ = run(capsys, "generate", tmp_path, "--images", 0, "--sequences", 0)
    assert code == 0
    assert json.loads(out)["images_written"] == 0
    code, out, _ = run(capsys, "config")
    assert json.loads(out)["detector"]["min_radius"] == 8.0
    with pytest.raises(SystemExit):
        main(["generate", str(tmp_path), "--images", "-1"])


def test_settings_file_is_used(tmp_path, capsys, scene):
    write_image(tmp_path / "in.png", scene((200, 200, 40, "red")))
    (tmp_path / "s.json").write_text('{"detector": {"min_radius": 60}}', encoding="utf-8")
    code, out, _ = run(capsys, "detect", tmp_path / "in.png", "--config", tmp_path / "s.json")
    assert code == 0
    assert json.loads(out) == []


def test_errors_are_short_messages(tmp_path, capsys):
    for arguments in (
        ("detect", tmp_path / "missing.png"),
        ("track", tmp_path / "missing"),
        ("config", "--config", tmp_path / "missing.json"),
    ):
        code, out, err = run(capsys, *arguments)
        assert code == 2
        assert err.startswith("error: ")
        assert out == ""


# The next tests document the original defects. If one fails, someone has
# changed the preserved baseline.
@pytest.fixture
def original(tmp_path):
    def detect(image):
        path = tmp_path / "image.png"
        cv2.imwrite(str(path), image)
        return detect_colored_circles(str(path))

    return detect


def test_original_works_in_its_own_conditions(original, scene):
    found = original(scene((200, 200, 70, "blue"), (450, 250, 75, "red")))
    assert sorted(c["color"] for c in found) == ["blue", "red"]


def test_original_misses_small_circles(original, scene):
    assert original(scene((200, 200, 35, "red"))) == []


def test_original_calls_dark_grey_blue(original, scene):
    assert original(scene((200, 200, 70, (50, 50, 50)), noise=0))[0]["color"] == "blue"


def test_original_accepts_a_square(original, scene):
    image = scene()
    cv2.rectangle(image, (200, 150), (320, 270), (45, 45, 110), -1)
    assert len(original(image)) == 1


def test_original_hides_unreadable_files(tmp_path, capsys):
    assert detect_colored_circles(str(tmp_path / "missing.png")) == []
    assert "Could not read" in capsys.readouterr().out


def test_original_loses_fast_circles(tmp_path, scene):
    paths = []
    for i in range(3):
        paths.append(str(tmp_path / f"{i}.png"))
        cv2.imwrite(paths[-1], scene((150 + 40 * i, 200, 60, "red")))
    assert [row["circle_id"] for row in track_circles_over_time(paths)["table"]] == [1, 2, 3]


def test_original_output_is_unchanged(original):
    """Fingerprint of the baseline on a fixed scene."""
    image = np.full((480, 640, 3), 180, np.uint8)
    cv2.circle(image, (200, 200), 70, (45, 45, 110), -1)
    assert original(image) == [{"x": 200, "y": 200, "radius": 70, "color": "red"}]
