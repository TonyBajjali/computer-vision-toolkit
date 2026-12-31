"""Classical computer vision toolkit: circles, tracking, lines and rectangles."""

from .circles import Circle, detect_circles
from .config import (
    ColourConfig,
    DetectorConfig,
    HueBand,
    RectangleConfig,
    ToolkitConfig,
    TrackerConfig,
)
from .errors import ConfigError, ImageReadError, ToolkitError
from .hough import hough_transform, strongest_lines
from .rectangles import Rectangle, detect_rectangles
from .tracking import CircleTracker, TrackedCircle, track_images

__version__ = "1.0.0"

__all__ = [
    "Circle",
    "CircleTracker",
    "ColourConfig",
    "ConfigError",
    "DetectorConfig",
    "HueBand",
    "ImageReadError",
    "Rectangle",
    "RectangleConfig",
    "ToolkitConfig",
    "ToolkitError",
    "TrackedCircle",
    "TrackerConfig",
    "detect_circles",
    "detect_rectangles",
    "hough_transform",
    "strongest_lines",
    "track_images",
]
