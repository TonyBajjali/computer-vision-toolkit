from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from cvtoolkit import (
    ColourConfig,
    ConfigError,
    DetectorConfig,
    HueBand,
    ImageReadError,
    ToolkitConfig,
)
from cvtoolkit.colour import classify_pixels, in_band
from cvtoolkit.imageio import list_images, read_image, write_image

LIGHT = np.array([0.7, 0.7, 0.7])


def pixels(hue, saturation, value):
    hsv = np.uint8([[[hue, saturation, value]] * 50])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0].astype(np.float32) / 255


def test_red_band_wraps_around_zero():
    hue = np.array([0, 10, 15, 16, 164, 165, 179])
    assert in_band(hue, 165, 15).tolist() == [True, True, True, False, False, True, True]


@pytest.mark.parametrize(
    ("hue", "name"),
    [(0, "red"), (178, "red"), (60, "green"), (110, "blue"), (28, "unknown"), (150, "unknown")],
)
def test_hues(hue, name):
    assert classify_pixels(pixels(hue, 180, 140), LIGHT)[0] == name


def test_black_is_not_blue():
    assert classify_pixels(pixels(110, 20, 45), LIGHT)[0] == "black"
    assert classify_pixels(pixels(0, 0, 40), LIGHT)[0] == "black"


def test_grey_is_unknown():
    assert classify_pixels(pixels(0, 0, 150), LIGHT)[0] == "unknown"


def test_no_pixels():
    assert classify_pixels(np.empty((0, 3)), LIGHT) == ("unknown", 0.0)


def test_minimum_share_of_votes():
    mixed = np.vstack(
        [pixels(0, 200, 140)[:17], pixels(60, 200, 140)[:17], pixels(110, 200, 140)[:16]]
    )
    assert classify_pixels(mixed, LIGHT)[0] == "unknown"
    assert classify_pixels(mixed, LIGHT, ColourConfig(min_share=0.3))[0] in ("red", "green")


def test_new_colour_by_configuration():
    config = ColourConfig(bands=(HueBand("yellow", 22, 34),))
    assert classify_pixels(pixels(28, 200, 200), LIGHT, config)[0] == "yellow"


@pytest.mark.parametrize("hue", [-1, 180, 200, 1.5])
def test_hues_outside_opencv_range_are_refused(hue):
    with pytest.raises(ConfigError):
        HueBand("red", 0, hue)


@pytest.mark.parametrize(
    "values",
    [
        {"min_radius": 0},
        {"max_radius_fraction": 1.5},
        {"min_contrast": float("nan")},
        {"component_method": "magic"},
        {"ransac_iterations": 0},
        {"min_interior": 0},
    ],
)
def test_bad_detector_values(values):
    with pytest.raises(ConfigError):
        DetectorConfig(**values)


def test_configuration_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(ToolkitConfig().to_json(), encoding="utf-8")
    assert ToolkitConfig.load(path) == ToolkitConfig()


@pytest.mark.parametrize(
    "data",
    [
        [],
        {"other": {}},
        {"detector": {"min_radus": 5}},
        {"detector": {"min_radius": "5"}},
        {"detector": {"ransac_iterations": 2.5}},
        {"detector": {"colour": {"bands": [{"name": "x"}]}}},
        {"tracker": {"max_missed": True}},
        {"detector": 3},
    ],
)
def test_bad_configuration_files(tmp_path, data):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ConfigError):
        ToolkitConfig.load(path)


def test_missing_or_broken_configuration(tmp_path):
    with pytest.raises(ConfigError):
        ToolkitConfig.load(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError):
        ToolkitConfig.load(tmp_path / "bad.json")


def test_unreadable_images_raise(tmp_path):
    with pytest.raises(ImageReadError):
        read_image(tmp_path / "missing.png")
    for name, content in (
        ("empty.png", b""),
        ("text.png", b"not an image"),
        ("cut.png", b"\x89PNG\r\n\x1a\n"),
    ):
        (tmp_path / name).write_bytes(content)
        with pytest.raises(ImageReadError):
            read_image(tmp_path / name)


def test_error_message_does_not_reveal_the_folder(tmp_path):
    with pytest.raises(ImageReadError) as caught:
        read_image(tmp_path / "missing.png")
    assert str(tmp_path) not in str(caught.value)


def test_oversized_file_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    write_image(path, np.zeros((50, 50, 3), np.uint8))
    monkeypatch.setattr("cvtoolkit.imageio.MAX_PIXELS", 100)
    with pytest.raises(ImageReadError):
        read_image(path)
    monkeypatch.setattr("cvtoolkit.imageio.MAX_FILE_BYTES", 10)
    with pytest.raises(ImageReadError):
        read_image(path)


def test_non_ascii_path_round_trip(tmp_path):
    path = tmp_path / "תמונה" / "één.png"
    image = np.random.default_rng(1).integers(0, 255, (20, 30, 3), np.uint8)
    write_image(path, image)
    assert np.array_equal(read_image(path), image)


def test_list_images(tmp_path):
    with pytest.raises(ImageReadError):
        list_images(tmp_path)
    for name in ("b.png", "a.JPG", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in list_images(tmp_path)] == ["a.JPG", "b.png"]
    with pytest.raises(ImageReadError):
        list_images(tmp_path / "missing")
