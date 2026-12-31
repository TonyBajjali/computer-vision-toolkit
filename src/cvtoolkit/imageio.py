"""Reading and writing images with clear errors.

The original script replaced an unreadable file with a black image and carried
on, so a missing photo looked like "no circles found". Here it is an error.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .errors import ImageReadError

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_PIXELS = 50_000_000
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def check_image(image: np.ndarray) -> np.ndarray:
    """Return an 8-bit BGR image, or raise ``ImageReadError``."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageReadError("the image is empty")
    if image.dtype != np.uint8:
        raise ImageReadError(f"expected an 8-bit image, got {image.dtype}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ImageReadError(f"unsupported image shape {image.shape}")


def read_image(path: str | Path) -> np.ndarray:
    """Read an image file as 8-bit BGR. Works with non-ASCII Windows paths."""
    path = Path(path)
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ImageReadError(f"{path.name}: file is larger than {MAX_FILE_BYTES} bytes")
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as error:
        raise ImageReadError(f"{path.name}: {error.strerror or error}") from error
    if data.size == 0:
        raise ImageReadError(f"{path.name}: file is empty")
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ImageReadError(f"{path.name}: could not be decoded") from error
    if image is None:
        raise ImageReadError(f"{path.name}: not a readable image")
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise ImageReadError(f"{path.name}: more than {MAX_PIXELS} pixels")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    """Write an image; the format follows the file extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok, data = cv2.imencode(path.suffix or ".png", image)
    except cv2.error as error:
        raise ImageReadError(f"{path.name}: unsupported image format") from error
    if not ok:
        raise ImageReadError(f"{path.name}: could not be encoded")
    path.write_bytes(data.tobytes())


def list_images(folder: str | Path) -> list[Path]:
    """Image files of a folder in name order (the frame order of a sequence)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ImageReadError(f"{folder.name}: not a folder")
    found = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise ImageReadError(f"{folder.name}: contains no images")
    return found
