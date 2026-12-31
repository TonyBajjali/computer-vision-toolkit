"""Configuration for detection, tracking and rectangle search.

Every number that was hard-coded in the original scripts is a named, validated
field here. Sizes are relative to the image or to the smallest circle where
that makes sense, so the same settings work at different resolutions.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .errors import ConfigError

OPENCV_MAX_HUE = 179  # OpenCV stores hue as 0-179 in 8-bit images


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_finite(section: Any) -> None:
    for item in fields(section):
        value = getattr(section, item.name)
        if isinstance(value, float):
            _require(math.isfinite(value), f"{item.name} must be a finite number")


@dataclass(frozen=True)
class HueBand:
    """A named hue interval. ``low > high`` means it wraps around red (179 -> 0)."""

    name: str
    low: int
    high: int

    def __post_init__(self) -> None:
        for value in (self.low, self.high):
            _require(
                isinstance(value, int) and 0 <= value <= OPENCV_MAX_HUE,
                f"hue band '{self.name}': {value!r} is outside 0-{OPENCV_MAX_HUE}",
            )


DEFAULT_BANDS = (
    HueBand("red", 165, 15),
    HueBand("green", 35, 88),
    HueBand("blue", 89, 135),
)


@dataclass(frozen=True)
class ColourConfig:
    """How the pixels of one circle vote for a colour name."""

    bands: tuple[HueBand, ...] = DEFAULT_BANDS
    sample_radius: float = 0.8  # share of the radius that is sampled
    min_share: float = 0.40  # votes needed by the winning colour
    min_chroma: float = 5.0  # below this Lab chroma a pixel has no hue
    dark_chroma_slope: float = 0.4  # dark pixels need this much more per lightness
    max_dark_chroma: float = 13.0  # ... but never more than this
    black_lightness: float = 40.0  # Lab lightness (0-100) after exposure scaling

    def __post_init__(self) -> None:
        _check_finite(self)
        _require(len(self.bands) > 0, "at least one hue band is required")
        names = [band.name for band in self.bands]
        _require(len(set(names)) == len(names), "hue band names must be unique")
        _require(0 < self.sample_radius <= 1, "sample_radius must be in (0, 1]")
        _require(0 < self.min_share <= 1, "min_share must be in (0, 1]")
        _require(self.min_chroma >= 0, "min_chroma must not be negative")
        _require(self.dark_chroma_slope >= 0, "dark_chroma_slope must not be negative")
        _require(0 <= self.black_lightness <= 100, "black_lightness must be 0-100")


@dataclass(frozen=True)
class DetectorConfig:
    """Circle detection settings."""

    min_radius: float = 8.0
    max_radius_fraction: float = 0.45  # of the shorter image side
    min_contrast: float = 7.0  # smallest useful Lab distance to the background
    noise_factor: float = 4.5  # threshold in units of measured background noise
    blur_fraction: float = 0.002  # Gaussian sigma relative to the shorter side
    min_axis_ratio: float = 0.70  # short / long axis; 0.7 is a view tilted by 45 degrees
    max_outline_deviation: float = 0.02  # outline spread around the fitted ellipse
    max_edge_width: float = 0.16  # softest accepted edge, relative to the radius
    min_arc_coverage: float = 0.42  # visible share of an overlapped outline
    min_longest_arc: float = 0.20  # longest unbroken arc, share of the outline
    min_convex_coverage: float = 0.60  # stricter for shapes without a notch
    min_interior: float = 0.60  # share of the disc that is foreground
    ransac_iterations: int = 400
    ransac_seed: int = 7
    max_circles_per_component: int = 6
    component_method: str = "opencv"  # or "dfs": the original 2024 search
    colour: ColourConfig = field(default_factory=ColourConfig)

    def __post_init__(self) -> None:
        _check_finite(self)
        _require(self.min_radius >= 3, "min_radius must be at least 3 pixels")
        _require(0 < self.max_radius_fraction <= 1, "max_radius_fraction must be in (0, 1]")
        _require(self.min_contrast > 0, "min_contrast must be positive")
        _require(self.noise_factor > 0, "noise_factor must be positive")
        _require(0 <= self.blur_fraction < 0.1, "blur_fraction must be in [0, 0.1)")
        for name in (
            "min_axis_ratio",
            "min_arc_coverage",
            "min_longest_arc",
            "min_convex_coverage",
            "min_interior",
        ):
            _require(0 < getattr(self, name) <= 1, f"{name} must be in (0, 1]")
        _require(self.max_outline_deviation > 0, "max_outline_deviation must be positive")
        _require(self.max_edge_width > 0, "max_edge_width must be positive")
        _require(1 <= self.ransac_iterations <= 5000, "ransac_iterations must be 1-5000")
        _require(
            1 <= self.max_circles_per_component <= 50,
            "max_circles_per_component must be 1-50",
        )
        _require(
            self.component_method in ("opencv", "dfs"),
            "component_method must be 'opencv' or 'dfs'",
        )


@dataclass(frozen=True)
class TrackerConfig:
    """Settings for matching circles between frames."""

    gate_radius: float = 1.3  # search distance in circle radii
    min_gate: float = 20.0  # ... but never less than this many pixels
    colour_penalty: float = 0.5  # added cost when the colour differs
    size_penalty: float = 1.0  # cost per relative radius difference
    max_missed: int = 10  # frames a hidden circle keeps its identity
    velocity_smoothing: float = 0.6  # weight of the newest movement

    def __post_init__(self) -> None:
        _check_finite(self)
        _require(self.gate_radius > 0, "gate_radius must be positive")
        _require(self.min_gate > 0, "min_gate must be positive")
        _require(self.colour_penalty >= 0, "colour_penalty must not be negative")
        _require(self.size_penalty >= 0, "size_penalty must not be negative")
        _require(self.max_missed >= 0, "max_missed must not be negative")
        _require(0 <= self.velocity_smoothing <= 1, "velocity_smoothing must be in [0, 1]")


@dataclass(frozen=True)
class RectangleConfig:
    """Settings for the Hough-based rectangle search."""

    blur_sigma: float = 1.4
    canny_low: float = 40.0
    canny_high: float = 100.0
    theta_step: float = 1.0  # degrees
    max_lines: int = 24
    min_votes_fraction: float = 0.07  # of the shorter image side
    angle_tolerance: float = 3.0  # degrees, for parallel and perpendicular
    min_side: float = 25.0
    min_edge_support: float = 0.80  # share of each side backed by edges

    def __post_init__(self) -> None:
        _check_finite(self)
        _require(self.blur_sigma > 0, "blur_sigma must be positive")
        _require(0 < self.canny_low <= self.canny_high, "need 0 < canny_low <= canny_high")
        _require(0.1 <= self.theta_step <= 10, "theta_step must be 0.1-10 degrees")
        _require(4 <= self.max_lines <= 60, "max_lines must be 4-60")
        _require(0 < self.min_votes_fraction <= 1, "min_votes_fraction must be in (0, 1]")
        _require(0 < self.angle_tolerance < 45, "angle_tolerance must be in (0, 45)")
        _require(self.min_side > 1, "min_side must be greater than 1")
        _require(0 < self.min_edge_support <= 1, "min_edge_support must be in (0, 1]")


@dataclass(frozen=True)
class ToolkitConfig:
    """Everything together, as stored in a JSON settings file."""

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    rectangles: RectangleConfig = field(default_factory=RectangleConfig)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolkitConfig:
        """Build from nested dictionaries. Unknown keys are errors, not ignored."""
        _require(isinstance(data, dict), "the settings must be a JSON object")
        sections: dict[str, Any] = {}
        types = {
            "detector": DetectorConfig,
            "tracker": TrackerConfig,
            "rectangles": RectangleConfig,
        }
        for name, values in data.items():
            _require(name in types, f"unknown settings section '{name}'")
            _require(isinstance(values, dict), f"section '{name}' must be an object")
            values = dict(values)
            if name == "detector" and "colour" in values:
                values["colour"] = _colour_from_dict(values["colour"])
            sections[name] = _build(types[name], values, name)
        return cls(**sections)

    @classmethod
    def load(cls, path: str | Path) -> ToolkitConfig:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ConfigError(f"could not read settings file: {error}") from error
        return cls.from_dict(data)


def _build(kind: type, values: dict[str, Any], label: str) -> Any:
    known = {item.name: item.default for item in fields(kind)}
    for key, value in values.items():
        _require(key in known, f"unknown setting '{label}.{key}'")
        default = known[key]
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
            _require(numeric, f"'{label}.{key}' must be a number")
            if isinstance(default, int):
                _require(float(value).is_integer(), f"'{label}.{key}' must be a whole number")
                values = {**values, key: int(value)}
            else:
                values = {**values, key: float(value)}
    return kind(**values)


def _colour_from_dict(values: Any) -> ColourConfig:
    _require(isinstance(values, dict), "section 'colour' must be an object")
    values = dict(values)
    if "bands" in values:
        try:
            values["bands"] = tuple(HueBand(**band) for band in values["bands"])
        except TypeError as error:
            raise ConfigError(f"hue bands need name, low and high: {error}") from error
    return _build(ColourConfig, values, "colour")
