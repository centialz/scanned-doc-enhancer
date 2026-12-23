"""Validation helpers shared by the enhancement functions."""

from __future__ import annotations

from typing import Any

import numpy as np

from .errors import InvalidImageError


def validate_rgb_image(image: Any) -> None:
    """Check that ``image`` is a usable RGB image.

    A usable image is a NumPy array with dtype ``uint8``, three dimensions
    shaped ``(height, width, 3)``, and at least one pixel in each direction.
    Pixel values therefore range from 0 to 255, with channels in red,
    green, blue order.

    Raises
    ------
    InvalidImageError
        If any of those conditions is not met.
    """
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"Image must be a NumPy array. Received: {type(image).__name__}."
        )

    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"Image must have dtype uint8 with values from 0 to 255. Received: {image.dtype}."
        )

    if image.ndim != 3 or image.shape[2] != 3:
        raise InvalidImageError(
            "Image must have shape (height, width, 3) for RGB. "
            f"Received shape: {image.shape}."
        )

    height, width = int(image.shape[0]), int(image.shape[1])
    if height < 1 or width < 1:
        raise InvalidImageError(
            "Image must be at least 1 pixel tall and 1 pixel wide. "
            f"Received shape: {image.shape}."
        )
