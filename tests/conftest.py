from __future__ import annotations

import numpy as np
import pytest

from cvtoolkit.synthetic import BASE_BACKGROUND, BASE_COLOURS, _disc


@pytest.fixture
def scene():
    """Draw discs ``(x, y, radius, colour)`` on a plain 640 x 480 image."""

    def draw(*discs, background=BASE_BACKGROUND, size=(480, 640), noise=2.0):
        image = np.empty((*size, 3), np.uint8)
        image[:] = background
        for x, y, radius, colour in discs:
            paint = BASE_COLOURS.get(colour, colour)
            _disc(image, x, y, radius, paint)
        grain = np.random.default_rng(5).normal(0, noise, image.shape)
        return np.clip(image + grain, 0, 255).astype(np.uint8)

    return draw
