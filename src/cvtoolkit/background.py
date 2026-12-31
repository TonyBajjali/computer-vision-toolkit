"""Separating objects from the background without a fixed brightness threshold.

The original used one grey threshold (96) and one saturation threshold, which
only fits one lighting set-up. Here the background is modelled as a smooth
surface in Lab colour space, and a pixel counts as foreground when it is far
from that surface compared with the measured noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_FIT_SIZE = 160  # the surface is fitted on a reduced image of this size
_ITERATIONS = 8


@dataclass(frozen=True)
class Foreground:
    mask: np.ndarray  # uint8, 0 or 255
    distance: np.ndarray  # float32, Lab distance to the background surface
    smooth: np.ndarray  # float32 BGR in 0-1, the denoised image
    background: np.ndarray  # float32, the fitted Lab surface
    threshold: float


def _design_matrix(height: int, width: int) -> np.ndarray:
    """Columns 1, x, y, x*x, x*y, y*y with x and y scaled to [-1, 1]."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x = 2 * x / max(width - 1, 1) - 1
    y = 2 * y / max(height - 1, 1) - 1
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1).reshape(-1, 6)


def fit_background(lab: np.ndarray) -> np.ndarray:
    """Fit a quadratic surface to the background of a Lab image.

    Objects are outliers. Starting from the most common colour, each round
    fits only the pixels close to the current surface. This assumes that the
    background covers more of the image than any single object colour.
    """
    height, width = lab.shape[:2]
    scale = min(1.0, _FIT_SIZE / max(height, width))
    small_size = (max(8, round(width * scale)), max(8, round(height * scale)))
    small = cv2.resize(lab, small_size, interpolation=cv2.INTER_AREA)
    matrix = _design_matrix(small.shape[0], small.shape[1])
    pixels = small.reshape(-1, 3)

    surface = np.broadcast_to(_dominant_colour(pixels), pixels.shape)
    coefficients = np.zeros((6, 3), dtype=np.float32)
    for step in range(_ITERATIONS):
        distance = np.linalg.norm(pixels - surface, axis=1)
        spread = 1.4826 * float(np.median(distance))
        # Wide at first (lighting gradients), then narrow (exclude objects).
        limit = max(2.5 * spread, 18.0 - 2.0 * step, 4.0)
        inliers = distance < limit
        if np.count_nonzero(inliers) < 24:
            break
        coefficients = np.linalg.lstsq(matrix[inliers], pixels[inliers], rcond=None)[0]
        surface = matrix @ coefficients

    # Evaluate the smooth surface on the reduced grid, then enlarge it.
    grid = (matrix @ coefficients).reshape(small.shape).astype(np.float32)
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)


def _dominant_colour(pixels: np.ndarray) -> np.ndarray:
    """Centre of the fullest cell in a coarse Lab histogram."""
    cells = np.floor(pixels / 10.0).astype(np.int64)
    keys = cells[:, 0] * 1_000_000 + (cells[:, 1] + 100) * 1_000 + cells[:, 2] + 100
    values, counts = np.unique(keys, return_counts=True)
    return pixels[keys == values[np.argmax(counts)]].mean(axis=0)


def find_foreground(
    image: np.ndarray, min_contrast: float, noise_factor: float, blur_sigma: float
) -> Foreground:
    """Mark pixels whose colour differs clearly from the local background."""
    smooth = image.astype(np.float32) / 255.0
    if blur_sigma > 0:
        smooth = cv2.GaussianBlur(smooth, (0, 0), blur_sigma)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    background = fit_background(lab)
    distance = np.linalg.norm(lab - background, axis=2)

    near = distance[distance < np.percentile(distance, 60)]
    noise = float(near.mean()) if near.size else 0.0
    threshold = max(min_contrast, noise_factor * noise)
    # Real objects set an upper limit: noise must not hide a strong contrast.
    strong = distance[distance > min_contrast]
    if strong.size:
        threshold = min(threshold, max(min_contrast, 0.5 * float(np.percentile(strong, 95))))
    mask = np.where(distance > threshold, 255, 0).astype(np.uint8)
    return Foreground(mask, distance, smooth, background, threshold)
