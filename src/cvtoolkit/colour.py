"""Naming the colour of a circle.

The idea of the original is kept: pixels vote, and a colour needs a minimum
share of the votes. What changed: only pixels inside the circle vote (not a
100 x 100 square), brightness no longer decides between red, green and blue,
and black is a colour of its own, judged relative to the background brightness.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import ColourConfig

UNKNOWN = "unknown"
BLACK = "black"
REFERENCE_BRIGHTNESS = 0.7  # mean BGR level given to the background
MAX_EXPOSURE = 3.0


def in_band(hue: np.ndarray, low: int, high: int) -> np.ndarray:
    """True where a hue lies in the band; handles the wrap-around at 179/0."""
    if low <= high:
        return (hue >= low) & (hue <= high)
    return (hue >= low) | (hue <= high)


def classify_pixels(
    bgr: np.ndarray, background: np.ndarray, config: ColourConfig | None = None
) -> tuple[str, float]:
    """Name the colour of an ``(n, 3)`` array of BGR pixels scaled to 0-1.

    Returns the name and its share of the votes. ``background`` is the BGR
    colour of the background at the circle. All pixels are first scaled so that
    this background would have a standard brightness: in dim light the colours
    of an object lose strength together with the background.
    """
    config = config or ColourConfig()
    if bgr.size == 0:
        return UNKNOWN, 0.0
    exposure = REFERENCE_BRIGHTNESS / max(float(np.mean(background)), 1e-3)
    exposure = min(max(exposure, 1 / MAX_EXPOSURE), MAX_EXPOSURE)
    strip = np.clip(bgr.reshape(1, -1, 3) * exposure, 0.0, 1.0).astype(np.float32)
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB)[0]
    hue = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[0, :, 0] / 2.0  # 0-360 to 0-180
    hue = np.floor(hue)

    lightness = lab[:, 0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    dark = lightness < config.black_lightness
    # Black paint is rarely perfectly neutral, so dark pixels need more chroma.
    stricter = config.min_chroma + config.dark_chroma_slope * lightness
    stricter = np.minimum(stricter, max(config.max_dark_chroma, config.min_chroma))
    needed = np.where(dark, stricter, config.min_chroma)
    coloured = chroma >= needed

    votes = {BLACK: float(np.mean(~coloured & dark))}
    for band in config.bands:
        votes[band.name] = float(np.mean(coloured & in_band(hue, band.low, band.high)))
    winner = max(votes, key=lambda name: votes[name])
    share = votes[winner]
    return (winner, share) if share >= config.min_share else (UNKNOWN, share)
